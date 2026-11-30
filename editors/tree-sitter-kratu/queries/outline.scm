(source_file
  "module" @context
  name: (_) @name) @item

(const_declaration
  "const" @context
  name: (_) @name) @item

(struct_declaration
  "struct" @context
  name: (_) @name) @item

(enum_declaration
  "enum" @context
  name: (_) @name) @item

(enum_variant
  name: (_) @name) @item

(tag_declaration
  "tag" @context
  name: (_) @name) @item

(relation_declaration
  "relation" @context
  name: (_) @name) @item

(component_declaration
  "component" @context
  name: (_) @name) @item

(resource_declaration
  "resource" @context
  name: (_) @name) @item

(event_declaration
  "event" @context
  name: (_) @name) @item

(message_declaration
  "message" @context
  name: (_) @name) @item

(field_declaration
  name: (_) @name) @item

(state_declaration
  "state" @context
  name: (_) @name) @item

(substate_declaration
  "substate" @context
  name: (_) @name) @item

(state_variant
  name: (_) @name) @item

(fsm_declaration
  "fsm" @context
  name: (_) @name) @item

(fsm_transition
  "transition" @context
  from: (_) @name) @item

(schedule_declaration
  "schedule" @context
  target: (_) @name) @item

(schedule_group
  kind: _ @context
  name: (_) @name) @item

(sys_declaration
  "sys" @context
  name: (_) @name) @item

(observer_declaration
  "on" @context
  component: (_) @name) @item

(observer_declaration
  "on" @context
  event: (_) @name) @item

(fn_declaration
  "fn" @context
  name: (_) @name) @item

(prefab_declaration
  "prefab" @context
  name: (_) @name) @item
