#include "tree_sitter/parser.h"

#include <stdint.h>

enum TokenType {
    BLOCK_COMMENT,
};

static inline void advance(TSLexer *lexer) {
    lexer->advance(lexer, false);
}

void *tree_sitter_kratu_external_scanner_create(void) {
    return NULL;
}

void tree_sitter_kratu_external_scanner_destroy(void *payload) {
    (void)payload;
}

unsigned tree_sitter_kratu_external_scanner_serialize(void *payload, char *buffer) {
    (void)payload;
    (void)buffer;
    return 0;
}

void tree_sitter_kratu_external_scanner_deserialize(void *payload, const char *buffer, unsigned length) {
    (void)payload;
    (void)buffer;
    (void)length;
}

bool tree_sitter_kratu_external_scanner_scan(
    void *payload,
    TSLexer *lexer,
    const bool *valid_symbols
) {
    (void)payload;

    if (!valid_symbols[BLOCK_COMMENT]) {
        return false;
    }

    while (
        lexer->lookahead == ' ' ||
        lexer->lookahead == '\t' ||
        lexer->lookahead == '\r' ||
        lexer->lookahead == '\n'
    ) {
        lexer->advance(lexer, true);
    }

    if (lexer->lookahead != '/') {
        return false;
    }
    advance(lexer);
    if (lexer->lookahead != '*') {
        return false;
    }
    advance(lexer);

    uint32_t depth = 1;
    while (depth > 0 && !lexer->eof(lexer)) {
        if (lexer->lookahead == '/') {
            advance(lexer);
            if (lexer->lookahead == '*') {
                advance(lexer);
                depth++;
            }
        } else if (lexer->lookahead == '*') {
            advance(lexer);
            if (lexer->lookahead == '/') {
                advance(lexer);
                depth--;
            }
        } else {
            advance(lexer);
        }
    }

    if (depth == 0) {
        lexer->result_symbol = BLOCK_COMMENT;
        return true;
    }

    return false;
}
