#![forbid(unsafe_code)]
//! Binary entry point for the `kratu-lsp` language server.
//!
//! Binds synchronous stdio transport via [`lsp_server::Connection::stdio`] and delegates to
//! [`kratu_lsp::run_server`].

use lsp_server::Connection;

fn main() {
    let (conn, io) = Connection::stdio();
    if kratu_lsp::run_server(&conn).is_err() || io.join().is_err() {
        std::process::exit(1);
    }
}
