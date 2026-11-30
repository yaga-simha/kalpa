//! Audio playback & one-shot sound synchronization (`bevy_audio`).
#![forbid(unsafe_code)]

use bevy_asset::AssetServer;
use bevy_audio::{
    AudioPlayer, AudioSink, AudioSinkPlayback, AudioSource, PlaybackMode, PlaybackSettings,
    SpatialAudioSink, Volume,
};
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use kalpa_abi::InlineStr;

use crate::sync_util::{load_opt_asset, mutate_contiguous_at, table_has_changes};

/// Hot audio emitter playback parameters (`16 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`PlaybackSettings`] and live [`AudioSink`] / [`SpatialAudioSink`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct AudioEmitter {
    /// Linear volume multiplier (`1.0` = nominal).
    pub volume: f32,
    /// Playback speed multiplier (`1.0` = normal speed).
    pub speed: f32,
    /// Non-zero plays/resumes; `0` pauses (`1` = playing).
    pub playing: u8,
    /// Non-zero loops forever; `0` plays once (`0` = once).
    pub looping: u8,
    /// Non-zero enables spatial stereo panning (`0` = non-spatial).
    pub spatial: u8,
    /// Non-zero mutes output (`0` = unmuted).
    pub muted: u8,
    /// Explicit zero padding (`16 B`).
    pub _pad: u32,
}

impl Default for AudioEmitter {
    fn default() -> Self {
        Self {
            volume: 1.0,
            speed: 1.0,
            playing: 1,
            looping: 0,
            spatial: 0,
            muted: 0,
            _pad: 0,
        }
    }
}

impl AudioEmitter {
    #[inline]
    pub(crate) fn playback_settings(&self) -> PlaybackSettings {
        PlaybackSettings {
            mode: if self.looping != 0 {
                PlaybackMode::Loop
            } else {
                PlaybackMode::Once
            },
            volume: Volume::Linear(self.volume),
            speed: self.speed,
            paused: self.playing == 0,
            muted: self.muted != 0,
            spatial: self.spatial != 0,
            ..Default::default()
        }
    }
}

/// Cold audio clip asset path paired with [`AudioEmitter`] (`132 B`, align `4`, zero padding).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(summary_tick)]
pub struct AudioAsset {
    /// Asset path to audio file (`.ogg`, `.wav`, `.mp3`, `.flac`, etc.).
    pub path: InlineStr<128>,
}

/// One-shot fire-and-forget sound message (`144 B`, align `4`, zero implicit padding).
///
/// Consumed in `PostUpdate` to spawn a transient [`AudioPlayer`] with [`PlaybackMode::Despawn`].
#[repr(C)]
#[derive(Message, Copy, Clone, Debug, PartialEq)]
pub struct PlaySound {
    /// Asset path to sound effect.
    pub path: InlineStr<128>,
    /// Linear volume multiplier (`1.0` = nominal).
    pub volume: f32,
    /// Playback speed multiplier (`1.0` = normal speed).
    pub speed: f32,
    /// Non-zero enables spatial stereo panning (`0` = non-spatial).
    pub spatial: u8,
    /// Explicit zero padding (`144 B`).
    pub _pad: [u8; 3],
}

impl Default for PlaySound {
    fn default() -> Self {
        Self {
            path: InlineStr::default(),
            volume: 1.0,
            speed: 1.0,
            spatial: 0,
            _pad: [0; 3],
        }
    }
}

/// Returns `true` when existing audio sinks must be stopped and removed so Bevy's
/// `play_queued_audio_system` restarts playback (either the asset changed or the active sink
/// type no longer matches `spatial`).
#[inline]
pub(crate) fn should_reset_audio_sink(
    asset_changed: bool,
    spatial: u8,
    has_sink: bool,
    has_spatial_sink: bool,
) -> bool {
    if !has_sink && !has_spatial_sink {
        return false;
    }
    asset_changed || (spatial != 0 && has_sink) || (spatial == 0 && has_spatial_sink)
}

fn update_live_sink<S: AudioSinkPlayback>(sink: &mut S, emitter: &AudioEmitter) {
    sink.set_volume(Volume::Linear(emitter.volume));
    sink.set_speed(emitter.speed);
    if emitter.muted != 0 {
        sink.mute();
    } else {
        sink.unmute();
    }
    if emitter.playing != 0 {
        sink.play();
    } else {
        sink.pause();
    }
}

type AudioEmitterQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Option<Ref<'static, AudioEmitter>>,
        Option<Ref<'static, AudioAsset>>,
        Option<&'static mut AudioPlayer>,
        Option<&'static mut PlaybackSettings>,
        Option<&'static mut AudioSink>,
        Option<&'static mut SpatialAudioSink>,
    ),
    Or<(With<AudioEmitter>, With<AudioAsset>)>,
>;

/// Bundled `SystemParam` for audio emitter and one-shot sound synchronization.
#[derive(SystemParam)]
pub(crate) struct AudioSyncParams<'w, 's> {
    emitters: AudioEmitterQuery<'w, 's>,
    play_sounds: MessageReader<'w, 's, PlaySound>,
}

impl AudioSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands, server: Option<&AssetServer>) {
        if let Ok(iter) = self.emitters.contiguous_iter_mut() {
            let default_emitter = AudioEmitter::default();
            for (
                entities,
                emitter_opt,
                asset_opt,
                mut player_opt,
                mut settings_opt,
                mut sink_opt,
                mut spatial_sink_opt,
            ) in iter
            {
                let e_parts = emitter_opt.map(ContiguousRef::split);
                let a_parts = asset_opt.map(ContiguousRef::split);
                let e_changed = e_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
                let a_changed = a_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
                if !e_changed && !a_changed {
                    continue;
                }
                let has_sink = sink_opt.is_some();
                let has_spatial_sink = spatial_sink_opt.is_some();
                let has_player = player_opt.is_some();

                for i in 0..entities.len() {
                    let ec = e_changed
                        && e_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    let ac = a_changed
                        && a_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    if !ec && !ac {
                        continue;
                    }
                    let entity = entities[i];
                    let emitter = e_parts.as_ref().map_or(&default_emitter, |(e, _)| &e[i]);
                    let settings = emitter.playback_settings();

                    if let Some(ref mut existing_settings) = settings_opt {
                        mutate_contiguous_at(existing_settings, i, |s| *s = settings);
                    }

                    if should_reset_audio_sink(ac, emitter.spatial, has_sink, has_spatial_sink) {
                        if let Some(ref mut sinks) = sink_opt {
                            sinks[i].stop();
                        }
                        if let Some(ref mut sinks) = spatial_sink_opt {
                            sinks[i].stop();
                        }
                        commands
                            .entity(entity)
                            .try_remove::<AudioSink>()
                            .try_remove::<SpatialAudioSink>();
                    } else {
                        if let Some(ref mut sinks) = sink_opt {
                            mutate_contiguous_at(sinks, i, |s| update_live_sink(s, emitter));
                        }
                        if let Some(ref mut sinks) = spatial_sink_opt {
                            mutate_contiguous_at(sinks, i, |s| update_live_sink(s, emitter));
                        }
                    }

                    let reload_asset = !has_player || ac;
                    if reload_asset && let Some((assets, _)) = a_parts.as_ref() {
                        let asset = &assets[i];
                        if asset.path.as_str().is_empty() {
                            if has_player {
                                commands.entity(entity).try_remove::<AudioPlayer>();
                            }
                        } else if let Some(handle) =
                            load_opt_asset::<AudioSource>(server, &asset.path)
                        {
                            if let Some(ref mut players) = player_opt {
                                mutate_contiguous_at(players, i, |p| p.0 = handle);
                            } else {
                                commands
                                    .entity(entity)
                                    .insert((AudioPlayer::new(handle), settings));
                            }
                        }
                    }
                }
            }
        }

        if self.play_sounds.is_empty() {
            return;
        }
        let Some(server) = server else {
            self.play_sounds.clear();
            return;
        };
        for msg in self.play_sounds.read() {
            let Some(handle) = load_opt_asset::<AudioSource>(Some(server), &msg.path) else {
                continue;
            };
            commands.spawn((
                AudioPlayer::new(handle),
                PlaybackSettings {
                    mode: PlaybackMode::Despawn,
                    volume: Volume::Linear(msg.volume),
                    speed: msg.speed,
                    spatial: msg.spatial != 0,
                    ..PlaybackSettings::DESPAWN
                },
            ));
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<AudioEmitter>() == 16);
    assert!(core::mem::align_of::<AudioEmitter>() == 4);
    assert!(core::mem::size_of::<AudioAsset>() == 132);
    assert!(core::mem::align_of::<AudioAsset>() == 4);
    assert!(core::mem::size_of::<PlaySound>() == 144);
    assert!(core::mem::align_of::<PlaySound>() == 4);
};

#[cfg(test)]
mod tests {
    use super::should_reset_audio_sink;

    #[test]
    fn reset_sink_predicate_covers_asset_change_and_spatial_mismatch() {
        // No sinks attached -> never needs sink removal.
        assert!(!should_reset_audio_sink(true, 0, false, false));
        assert!(!should_reset_audio_sink(false, 1, false, false));

        // Matching sink with unchanged asset -> update live sink in place.
        assert!(!should_reset_audio_sink(false, 0, true, false));
        assert!(!should_reset_audio_sink(false, 1, false, true));

        // Asset changed -> must stop and remove any active sink so new clip starts.
        assert!(should_reset_audio_sink(true, 0, true, false));
        assert!(should_reset_audio_sink(true, 1, false, true));

        // Spatial flag mismatches active sink component -> must stop and remove sink.
        assert!(should_reset_audio_sink(false, 1, true, false));
        assert!(should_reset_audio_sink(false, 0, false, true));
    }
}
