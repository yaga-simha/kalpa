/**
 * @file Tree-sitter grammar for Kratu (.kratu)
 * @license MIT OR Apache-2.0
 *
 * Matches KRATU_SPEC.md §8 EBNF 1-to-1.
 */

/// <reference types="tree-sitter-cli/dsl" />
// @ts-check

const PREC = {
  or: 2,
  and: 3,
  cmp: 4,
  bitor: 5,
  bitxor: 6,
  bitand: 7,
  shift: 8,
  add: 9,
  mul: 10,
  cast: 11,
  unary: 12,
  postfix: 13,
  chain: 14,
  chain_dot: 15,
};

const CONTEXTUAL_KEYWORDS = [
  'require',
  'of',
  'entity',
  'transition',
  'when',
  'do',
  'on_enter',
  'tick',
  'on_exit',
  'set',
  'chain',
  'before',
  'after',
  'pre',
  'post',
  'children',
  'in_state',
  'query',
  'single',
  'prefab',
  'messages',
  'insert',
  'remove',
  'despawn',
  'add',
  'add_relation',
  'remove_relation',
  'related_from',
  'children_of',
  'opaque',
  'trigger',
  'send',
  'observe',
  'stop_propagation',
  'Entity',
  'Some',
  'None',
];

const SCHED_RESERVED_CTX = new Set(['set', 'chain', 'before', 'after', 'when']);

const HARD_KEYWORDS = [
  'module', 'use', 'extern', 'const', 'struct', 'enum', 'component', 'tag',
  'resource', 'state', 'substate', 'fsm', 'relation', 'event', 'message',
  'schedule', 'sys', 'on', 'fn', 'let', 'mut', 'if', 'else', 'for', 'in',
  'match', 'return', 'break', 'continue', 'as', 'true', 'false', 'spawn',
  'spawn_batch', 'set_state', 'once', 'while', 'loop',
];

function commaSep1(rule) {
  return seq(rule, repeat(seq(',', rule)), optional(','));
}

function sep1(sep, rule) {
  return seq(rule, repeat(seq(sep, rule)));
}

function makeBinaryRules($, expr) {
  const binaryCases = [
    [PREC.or, '||'],
    [PREC.and, '&&'],
    [PREC.cmp, choice('==', '!=', '<', '<=', '>', '>=')],
    [PREC.bitor, '|'],
    [PREC.bitxor, '^'],
    [PREC.bitand, '&'],
    [PREC.shift, choice('<<', '>>')],
    [PREC.add, choice('+', '-')],
    [PREC.mul, choice('*', '/', '%')],
  ];

  return choice(
    ...binaryCases.map(([p, op]) =>
      prec.left(p, seq(field('left', expr), field('operator', op), field('right', expr))),
    ),
  );
}

function makeNoStructExprRules($) {
  const expr = $._expr_no_struct;
  return choice(
    $._primary_expr_no_struct,
    alias(makeBinaryRules($, expr), $.binary_expression),
    alias(
      prec.left(PREC.cast, seq(field('value', expr), 'as', field('type', $.type))),
      $.cast_expression,
    ),
    alias(
      prec(PREC.unary, seq(field('operator', choice('-', '!', '~')), field('operand', expr))),
      $.unary_expression,
    ),
    alias(
      prec(PREC.postfix, seq(field('value', expr), '.', field('field', $._member_ident))),
      $.field_expression,
    ),
    alias(
      prec(
        PREC.postfix,
        seq(field('function', expr), '(', optional(field('arguments', $.argument_list)), ')'),
      ),
      $.call_expression,
    ),
    alias(
      prec(PREC.postfix, seq(field('value', expr), '[', field('index', $._expr), ']')),
      $.index_expression,
    ),
  );
}

function makePrimaryExprRules($, allowStruct) {
  const common = [
    $.int_literal,
    $.float_literal,
    $.string_literal,
    $.boolean_literal,
    $.unit_literal,
    $.parenthesized_expression,
    $.tuple_expression,
    $.array_expression,
    $.if_expression,
    $.match_expression,
    $.block,
    $.chain_expression,
    $.in_state_expression,
    $.some_expression,
    $.none_expression,
    $.path,
  ];
  if (allowStruct) {
    return choice(...common);
  }
  return choice(...common);
}

module.exports = grammar({
  name: 'kratu',

  extras: $ => [
    /\s/,
    $.line_comment,
    $.block_comment,
  ],

  externals: $ => [
    $.block_comment,
  ],

  word: $ => $.identifier,

  conflicts: $ => [
    [$.chain_expression],
  ],

  rules: {
    source_file: $ => seq(
      repeat($.attribute),
      'module',
      field('name', $.path),
      ';',
      repeat($._item),
    ),

    // --- Comments ---
    line_comment: _ => token(seq('//', /[^\n]*/)),

    // --- Identifiers & Contextual Keywords ---
    identifier: _ => /[a-zA-Z_][a-zA-Z0-9_]*/,

    _ident_or_ctx: $ => choice(
      $.identifier,
      ...CONTEXTUAL_KEYWORDS,
      'Option',
      'InlineStr',
    ),

    _member_ident: $ => choice(
      $._ident_or_ctx,
      ...HARD_KEYWORDS,
    ),

    _ident_no_transition: $ => choice(
      $.identifier,
      ...CONTEXTUAL_KEYWORDS.filter(kw => kw !== 'transition'),
      'Option',
      'InlineStr',
    ),

    _ident_no_sched_kw: $ => choice(
      $.identifier,
      ...CONTEXTUAL_KEYWORDS.filter(kw => !SCHED_RESERVED_CTX.has(kw)),
      'Option',
      'InlineStr',
    ),

    _ident_no_children: $ => choice(
      $.identifier,
      ...CONTEXTUAL_KEYWORDS.filter(kw => kw !== 'children'),
      'Option',
      'InlineStr',
    ),

    // --- Attributes, Paths & Types ---
    attribute: $ => seq(
      '@',
      field('name', $._ident_or_ctx),
      optional(seq('(', optional(choice($.meta_kv_list, $.int_literal)), ')')),
    ),

    meta_kv_list: $ => commaSep1($.meta_kv),

    meta_kv: $ => seq(
      field('key', $._ident_or_ctx),
      ':',
      field('value', $._meta_value),
    ),

    _meta_value: $ => choice(
      $.meta_number,
      $.string_literal,
      $.boolean_literal,
      $.meta_array,
    ),

    meta_number: $ => seq(
      optional('-'),
      choice($.int_literal, $.float_literal),
    ),

    meta_array: $ => seq(
      '[',
      optional(commaSep1($._meta_value)),
      ']',
    ),

    path: $ => sep1('::', $._ident_or_ctx),

    _schedule_path: $ => seq(
      $._ident_no_sched_kw,
      repeat(seq('::', $._ident_or_ctx)),
    ),

    _spawn_path: $ => seq(
      $._ident_no_children,
      repeat(seq('::', $._ident_or_ctx)),
    ),

    type: $ => choice(
      $.array_type,
      $.option_type,
      $.inline_str_type,
      $.unit_type,
      $.tuple_type,
      $.path,
    ),

    unit_type: _ => seq('(', ')'),

    tuple_type: $ => seq('(', $.type, ',', optional(commaSep1($.type)), ')'),

    array_type: $ => seq(
      '[',
      field('element', $.type),
      ';',
      field('length', choice($.int_literal, $.path)),
      ']',
    ),

    option_type: $ => prec(2, seq(
      'Option',
      '<',
      field('inner', $.type),
      '>',
    )),

    inline_str_type: $ => prec(2, seq(
      'InlineStr',
      '<',
      field('length', $.int_literal),
      '>',
    )),

    // --- Top-Level Items ---
    _item: $ => seq(
      repeat($.attribute),
      choice(
        $.use_declaration,
        $.extern_declaration,
        $.const_declaration,
        $.struct_declaration,
        $.enum_declaration,
        $.tag_declaration,
        $.relation_declaration,
        $.component_declaration,
        $.resource_declaration,
        $.event_declaration,
        $.message_declaration,
        $.state_declaration,
        $.substate_declaration,
        $.fsm_declaration,
        $.schedule_declaration,
        $.sys_declaration,
        $.observer_declaration,
        $.fn_declaration,
        $.prefab_declaration,
      ),
    ),

    use_declaration: $ => seq(
      'use',
      field('path', $.path),
      ';',
    ),

    extern_declaration: $ => choice(
      seq(
        'extern',
        field('kind', choice(
          'component',
          'struct',
          seq(optional('opaque'), 'resource'),
          seq(optional('entity'), 'event'),
          'message',
          'sys',
          'set',
        )),
        commaSep1($.path),
        ';',
      ),
      seq(
        'extern',
        'fn',
        field('name', $.path),
        field('parameters', alias($.extern_parameter_list, $.parameter_list)),
        optional(seq('->', field('return_type', $.type))),
        ';',
      ),
    ),

    extern_parameter_list: $ => seq(
      '(',
      optional(commaSep1(alias($.extern_parameter, $.parameter))),
      ')',
    ),

    extern_parameter: $ => seq(
      field('name', $._ident_or_ctx),
      ':',
      optional(seq('&', optional('mut'))),
      field('type', $.type),
    ),

    const_declaration: $ => seq(
      'const',
      field('name', $._ident_or_ctx),
      ':',
      field('type', $.type),
      '=',
      field('value', $._expr),
      ';',
    ),

    struct_declaration: $ => seq(
      'struct',
      field('name', $._ident_or_ctx),
      field('body', $.field_block),
    ),

    enum_declaration: $ => seq(
      'enum',
      field('name', $._ident_or_ctx),
      '{',
      optional(commaSep1($.enum_variant)),
      '}',
    ),

    enum_variant: $ => seq(
      repeat($.attribute),
      field('name', $._ident_or_ctx),
      optional(field('body', $.field_block)),
      optional(seq('=', field('value', $.int_literal))),
    ),

    tag_declaration: $ => seq(
      'tag',
      commaSep1(field('name', $._ident_or_ctx)),
      ';',
    ),

    relation_declaration: $ => seq(
      'relation',
      field('name', $._ident_or_ctx),
      ';',
    ),

    component_declaration: $ => seq(
      'component',
      field('name', $._ident_or_ctx),
      optional($.require_clause),
      field('body', $.field_block),
    ),

    require_clause: $ => seq(
      'require',
      '(',
      commaSep1($.path),
      ')',
    ),

    resource_declaration: $ => seq(
      'resource',
      field('name', $._ident_or_ctx),
      field('body', $.field_block),
    ),

    event_declaration: $ => seq(
      optional('entity'),
      'event',
      field('name', $._ident_or_ctx),
      choice(';', field('body', $.field_block)),
    ),

    message_declaration: $ => seq(
      'message',
      field('name', $._ident_or_ctx),
      choice(';', field('body', $.field_block)),
    ),

    field_block: $ => seq(
      '{',
      optional(commaSep1($.field_declaration)),
      '}',
    ),

    field_declaration: $ => seq(
      repeat($.attribute),
      field('name', $._ident_or_ctx),
      ':',
      field('type', $.type),
      optional(seq('=', field('default', $._expr))),
    ),

    state_declaration: $ => seq(
      'state',
      field('name', $._ident_or_ctx),
      '{',
      optional(commaSep1($.state_variant)),
      '}',
    ),

    substate_declaration: $ => seq(
      'substate',
      field('name', $._ident_or_ctx),
      'of',
      field('parent', $.path),
      '{',
      optional(commaSep1($.state_variant)),
      '}',
    ),

    state_variant: $ => seq(
      repeat($.attribute),
      field('name', $._ident_or_ctx),
      optional(field('body', $.field_block)),
    ),

    _fsm_state_variant: $ => seq(
      repeat($.attribute),
      field('name', $._ident_no_transition),
      optional(field('fields', alias($._nonempty_field_block, $.field_block))),
      optional(field('body', $.fsm_variant_body)),
    ),

    _nonempty_field_block: $ => seq(
      '{',
      commaSep1($.field_declaration),
      '}',
    ),

    fsm_variant_body: $ => seq(
      '{',
      repeat(seq($.fsm_hook, optional(','))),
      '}',
    ),

    fsm_hook: $ => seq(
      field('kind', choice('on_enter', 'tick', 'on_exit')),
      field('closure', choice($.closure, $.block)),
    ),

    fsm_declaration: $ => seq(
      'fsm',
      field('name', $._ident_or_ctx),
      optional(field('parameters', $.sys_param_list)),
      'for',
      'entity',
      optional($.require_clause),
      optional($.query_source),
      '{',
      repeat(seq(alias($._fsm_state_variant, $.state_variant), optional(','))),
      repeat($.fsm_transition),
      '}',
    ),

    fsm_transition: $ => seq(
      'transition',
      field('from', $._ident_or_ctx),
      '->',
      field('to', $._ident_or_ctx),
      'when',
      field('condition', choice(
        seq('|', field('param', $._closure_param), '|', $._expr_no_struct),
        seq('||', $._expr_no_struct),
        $._expr_no_struct,
      )),
      optional(seq('do', field('action', $.closure))),
      ';',
    ),

    schedule_declaration: $ => seq(
      'schedule',
      field('target', $.schedule_ref),
      repeat($.schedule_modifier),
      '{',
      repeat($.schedule_node),
      '}',
    ),

    schedule_ref: $ => seq(
      field('name', $._ident_or_ctx),
      optional(seq('(', field('arg', $.path), ')')),
    ),

    schedule_modifier: $ => choice(
      seq(prec(2, choice('before', 'after')), '(', field('target', $.path), ')'),
      seq(prec(2, 'when'), field('condition', $._expr_no_struct)),
    ),

    schedule_node: $ => choice(
      $.schedule_group,
      $.schedule_once,
      seq(
        field('system', alias($._schedule_path, $.path)),
        repeat($.schedule_modifier),
        optional(','),
      ),
    ),

    schedule_group: $ => seq(
      field('kind', prec(2, choice('set', 'chain'))),
      field('name', $._ident_or_ctx),
      repeat($.schedule_modifier),
      '{',
      repeat($.schedule_node),
      '}',
      optional(','),
    ),

    schedule_once: $ => seq(
      'once',
      optional(seq('(', field('phase', choice('pre', 'post')), ')')),
      field('system', $.path),
      optional(','),
    ),

    sys_declaration: $ => seq(
      'sys',
      field('name', $._ident_or_ctx),
      optional(field('parameters', $.sys_param_list)),
      field('body', $.block),
    ),

    sys_param_list: $ => seq(
      '(',
      optional(commaSep1($.sys_param)),
      ')',
    ),

    sys_param: $ => seq(
      field('name', $._ident_or_ctx),
      ':',
      '&',
      optional('mut'),
      field('type', $.path),
    ),

    observer_declaration: $ => seq(
      'on',
      choice(
        prec(2, seq(
          field('kind', choice('add', 'remove')),
          '<',
          field('component', $.path),
          '>',
          '(',
          $.observer_target_param,
          repeat(seq(',', $.sys_param)),
          optional(','),
          ')',
        )),
        seq(
          field('event', $.path),
          '(',
          field('event_param', $._ident_or_ctx),
          optional(seq(
            ',',
            choice(
              $.observer_target_param,
              $.sys_param,
            ),
            repeat(seq(',', $.sys_param)),
          )),
          optional(','),
          ')',
        ),
      ),
      field('body', $.block),
    ),

    observer_target_param: $ => seq(
      field('name', $._ident_or_ctx),
      ':',
      'Entity',
    ),

    fn_declaration: $ => seq(
      'fn',
      field('name', $._ident_or_ctx),
      field('parameters', $.parameter_list),
      optional(seq('->', field('return_type', $.type))),
      field('body', $.block),
    ),

    parameter_list: $ => seq(
      '(',
      optional(commaSep1($.parameter)),
      ')',
    ),

    parameter: $ => seq(
      field('name', $._ident_or_ctx),
      ':',
      field('type', $.type),
    ),

    // --- Blocks, Statements & Declarative Spawning ---
    block: $ => seq(
      '{',
      repeat($._statement),
      optional($._expr),
      '}',
    ),

    _statement: $ => choice(
      $.let_statement,
      $.spawn_statement,
      $.spawn_batch_statement,
      $.insert_statement,
      $.remove_statement,
      $.despawn_statement,
      $.set_state_statement,
      $.relation_statement,
      $.trigger_statement,
      $.send_statement,
      $.stop_propagation_statement,
      $.for_statement,
      $.while_statement,
      $.loop_statement,
      $.break_statement,
      $.continue_statement,
      $.return_statement,
      $.log_statement,
      $.assert_statement,
      $.assignment_statement,
      $.expression_statement,
    ),

    let_statement: $ => seq(
      'let',
      choice(
        seq(optional('mut'), field('name', $._ident_or_ctx)),
        field('pattern', alias($._let_pattern, $.pattern)),
      ),
      optional(seq(':', field('type', $.type))),
      '=',
      field('value', $._expr),
      optional(seq('else', field('else_block', $.block))),
      ';',
    ),

    _let_pattern: $ => choice(
      seq(optional('-'), $.int_literal),
      $.boolean_literal,
      $.none_pattern,
      $.some_pattern,
      $.tuple_pattern,
      alias(
        seq(
          field('name', alias($._ident_or_ctx, $.path)),
          '{',
          optional(commaSep1($.field_pattern)),
          '}',
        ),
        $.struct_pattern,
      ),
      alias(
        seq(
          field('name', alias(seq($._ident_or_ctx, '::', sep1('::', $._ident_or_ctx)), $.path)),
          '{',
          optional(commaSep1($.field_pattern)),
          '}',
        ),
        $.struct_pattern,
      ),
      seq($._ident_or_ctx, '::', sep1('::', $._ident_or_ctx)),
    ),

    spawn_statement: $ => seq(
      'spawn',
      field('body', $.spawn_body),
      ';',
    ),

    spawn_body: $ => seq(
      '{',
      optional(commaSep1(choice($.prefab_spread_entry, $.component_init_entry))),
      optional($.children_block),
      '}',
    ),

    prefab_declaration: $ => seq(
      'prefab',
      field('name', $._ident_or_ctx),
      field('parameters', $.parameter_list),
      field('body', $.spawn_body),
    ),

    prefab_spread_entry: $ => seq(
      '..',
      field('prefab', alias($._spawn_path, $.path)),
      '(',
      optional($.argument_list),
      ')',
    ),

    component_init_entry: $ => choice(
      seq('observe', '(', field('handler', alias($._spawn_path, $.path)), ')'),
      seq(field('component', alias($._spawn_path, $.path)), '{', optional($.field_initializer_list), '}'),
      seq(field('component', alias($._spawn_path, $.path)), '(', optional($.argument_list), ')'),
      field('component', alias($._spawn_path, $.path)),
    ),

    children_block: $ => seq(
      'children',
      '[',
      optional(commaSep1(seq('spawn', $.spawn_body))),
      ']',
      optional(','),
    ),

    spawn_batch_statement: $ => seq(
      'spawn_batch',
      '(',
      field('start', $._expr),
      field('operator', choice('..', '..=')),
      field('end', $._expr),
      ',',
      choice(
        '||',
        seq('|', field('param', $._ident_or_ctx), '|'),
      ),
      field('body', $.spawn_body),
      ')',
      ';',
    ),

    insert_statement: $ => prec(2, seq(
      'insert',
      '(',
      field('entity', $._expr),
      ',',
      '{',
      optional(commaSep1($.component_init_entry)),
      '}',
      ')',
      ';',
    )),

    remove_statement: $ => prec(2, seq(
      'remove',
      '<',
      commaSep1($.path),
      '>',
      '(',
      field('entity', $._expr),
      ')',
      ';',
    )),

    despawn_statement: $ => prec(2, seq(
      'despawn',
      '(',
      field('entity', $._expr),
      ')',
      ';',
    )),

    stop_propagation_statement: $ => prec(2, seq(
      'stop_propagation',
      '(',
      ')',
      ';',
    )),

    set_state_statement: $ => seq(
      'set_state',
      '(',
      field('state', $.path),
      ')',
      ';',
    ),

    relation_statement: $ => prec(2, seq(
      choice('add_relation', 'remove_relation'),
      '<',
      field('relation', $.path),
      '>',
      '(',
      field('source', $._expr),
      ',',
      field('target', $._expr),
      ')',
      ';',
    )),

    trigger_statement: $ => prec(2, seq(
      'trigger',
      '(',
      field('event', $._expr),
      optional(seq(',', field('target', $._expr))),
      ')',
      ';',
    )),

    send_statement: $ => prec(2, seq(
      'send',
      '(',
      field('message', $._expr),
      ')',
      ';',
    )),

    for_statement: $ => seq(
      'for',
      field('binding', $._ident_or_ctx),
      'in',
      field('start', $._expr_no_struct),
      field('operator', choice('..', '..=')),
      field('end', $._expr_no_struct),
      field('body', $.block),
    ),

    while_statement: $ => seq(
      'while',
      field('condition', $._expr_no_struct),
      field('body', $.block),
    ),

    loop_statement: $ => seq(
      'loop',
      field('body', $.block),
    ),

    break_statement: _ => seq('break', ';'),

    continue_statement: _ => seq('continue', ';'),

    return_statement: $ => seq(
      'return',
      optional(field('value', $._expr)),
      ';',
    ),

    log_statement: $ => seq(
      field('macro', choice('trace!', 'debug!', 'info!', 'warn!', 'error!')),
      '(',
      field('format', $.string_literal),
      repeat(seq(',', $._expr)),
      optional(','),
      ')',
      ';',
    ),

    assert_statement: $ => seq(
      field('macro', 'assert!'),
      '(',
      field('condition', $._expr),
      ',',
      field('message', $.string_literal),
      optional(','),
      ')',
      ';',
    ),

    assignment_statement: $ => seq(
      field('left', $._expr),
      field('operator', choice('=', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<=', '>>=')),
      field('right', $._expr),
      ';',
    ),

    expression_statement: $ => choice(
      seq($._expr, ';'),
      prec(-1, choice($.if_expression, $.match_expression)),
    ),

    // --- Fluent Query & Message Chains ---
    chain_expression: $ => choice(
      seq(
        choice($.query_source, $.messages_source),
        repeat1(prec.dynamic(1, seq('.', $.chain_op))),
      ),
      seq(
        $.single_source,
        repeat(prec.dynamic(1, seq('.', $.chain_op))),
      ),
    ),

    query_source: $ => prec(2, seq(
      'query',
      '(',
      commaSep1($.query_term),
      ')',
    )),

    single_source: $ => prec(2, seq(
      'single',
      '(',
      commaSep1($.query_term),
      ')',
    )),

    query_term: $ => seq(
      field('name', $._ident_or_ctx),
      ':',
      choice(
        'Entity',
        seq(optional('?'), '&', optional('mut'), field('component', $.path)),
        seq('Option', '<', '&', optional('mut'), field('component', $.path), '>'),
      ),
    ),

    messages_source: $ => prec(2, seq(
      'messages',
      '<',
      field('message', $.path),
      '>',
      '(',
      ')',
    )),

    chain_op: $ => choice(
      seq(
        field('op', choice('with', 'without', 'changed', 'added')),
        '<',
        field('component', $.path),
        '>',
        '(',
        ')',
      ),
      seq(
        field('op', 'related_from'),
        '<',
        field('relation', $.path),
        '>',
        '(',
        field('argument', $._expr),
        ')',
      ),
      seq(
        field('op', choice('entity', 'named', 'probe', 'children_of')),
        '(',
        field('argument', $._expr),
        ')',
      ),
      seq(
        field('op', choice('filter', 'update', 'for_each', 'trigger', 'send', 'any')),
        '(',
        field('closure', $.closure),
        ')',
      ),
      seq(
        field('op', 'spawn'),
        '(',
        choice(
          '||',
          seq('|', optional(commaSep1(field('param', $._closure_param))), '|'),
        ),
        field('body', $.spawn_body),
        ')',
      ),
      seq(
        field('op', 'reduce'),
        '(',
        field('init', $._expr),
        ',',
        field('closure', $.closure),
        ')',
      ),
      seq(
        field('op', choice('despawn', 'count')),
        '(',
        ')',
      ),
    ),

    _closure_param: $ => choice(
      $._ident_or_ctx,
      $.closure_tuple_param,
    ),

    closure_tuple_param: $ => seq(
      '(',
      optional(commaSep1($._ident_or_ctx)),
      ')',
    ),

    closure: $ => choice(
      seq('||', field('body', $._expr)),
      seq(
        '|',
        optional(commaSep1(field('param', $._closure_param))),
        '|',
        field('body', $._expr),
      ),
    ),

    // --- Expressions & Patterns ---
    _expr: $ => choice(
      $._primary_expr,
      $.binary_expression,
      $.cast_expression,
      $.unary_expression,
      $.field_expression,
      $.call_expression,
      $.index_expression,
      $.struct_expression,
    ),
    _expr_no_struct: $ => makeNoStructExprRules($),

    _primary_expr: $ => makePrimaryExprRules($, true),
    _primary_expr_no_struct: $ => makePrimaryExprRules($, false),

    binary_expression: $ => makeBinaryRules($, $._expr),
    cast_expression: $ => prec.left(PREC.cast, seq(field('value', $._expr), 'as', field('type', $.type))),
    unary_expression: $ => prec(PREC.unary, seq(field('operator', choice('-', '!', '~')), field('operand', $._expr))),
    field_expression: $ => prec(PREC.postfix, seq(field('value', $._expr), '.', field('field', $._member_ident))),
    call_expression: $ => prec(
      PREC.postfix,
      seq(
        field('function', $._expr),
        '(',
        optional(field('arguments', $.argument_list)),
        ')',
      ),
    ),
    index_expression: $ => prec(PREC.postfix, seq(field('value', $._expr), '[', field('index', $._expr), ']')),

    struct_expression: $ => prec(PREC.postfix, seq(
      field('name', $.path),
      '{',
      optional(field('fields', $.field_initializer_list)),
      '}',
    )),

    field_initializer_list: $ => commaSep1($.field_initializer),

    field_initializer: $ => seq(
      field('field', $._ident_or_ctx),
      optional(seq(':', field('value', $._expr))),
    ),

    argument_list: $ => commaSep1(choice($.reference_expression, $._expr)),

    reference_expression: $ => seq(
      '&',
      optional('mut'),
      field('value', $._expr),
    ),

    parenthesized_expression: $ => seq('(', $._expr, ')'),

    tuple_expression: $ => seq('(', $._expr, ',', optional(commaSep1($._expr)), ')'),

    unit_literal: _ => seq('(', ')'),

    sparse_array_entry: $ => seq(
      field('index', $._expr),
      ':',
      field('value', $._expr),
    ),

    array_expression: $ => seq(
      '[',
      optional(choice(
        '..',
        seq(commaSep1($.sparse_array_entry), ',', '..', optional(',')),
        seq(field('element', $._expr), ';', field('count', $._expr)),
        commaSep1($._expr),
      )),
      ']',
    ),

    in_state_expression: $ => prec(2, seq(
      'in_state',
      '(',
      field('state', $.path),
      ')',
    )),

    some_expression: $ => prec(2, seq(
      'Some',
      '(',
      field('value', $._expr),
      ')',
    )),

    none_expression: _ => prec(2, 'None'),

    if_expression: $ => prec.right(seq(
      'if',
      choice(
        seq('let', field('pattern', $.pattern), '=', field('value', $._expr_no_struct)),
        field('condition', $._expr_no_struct),
      ),
      field('consequence', $.block),
      optional(seq('else', field('alternative', choice($.if_expression, $.block)))),
    )),

    match_expression: $ => seq(
      'match',
      field('value', $._expr_no_struct),
      '{',
      repeat(seq($.match_arm, optional(','))),
      '}',
    ),

    match_arm: $ => seq(
      field('pattern', $.pattern),
      '=>',
      field('body', $._expr),
    ),

    pattern: $ => choice(
      '_',
      seq(optional('-'), $.int_literal),
      $.boolean_literal,
      $.none_pattern,
      $.some_pattern,
      $.tuple_pattern,
      $.struct_pattern,
      $.path,
    ),

    struct_pattern: $ => seq(
      field('name', $.path),
      '{',
      optional(commaSep1($.field_pattern)),
      '}',
    ),

    field_pattern: $ => choice(
      '..',
      seq(
        field('field', $._ident_or_ctx),
        optional(seq(':', field('pattern', $.pattern))),
      ),
    ),

    tuple_pattern: $ => seq('(', optional(commaSep1($.pattern)), ')'),

    none_pattern: _ => prec(2, 'None'),

    some_pattern: $ => prec(2, seq(
      'Some',
      '(',
      field('inner', $.pattern),
      ')',
    )),

    // --- Literals ---
    boolean_literal: _ => choice('true', 'false'),

    int_literal: _ => token(
      choice(
        /(?:0x[0-9a-fA-F](?:_?[0-9a-fA-F])*|0b[01](?:_?[01])*|0o[0-7](?:_?[0-7])*)(?:_?(?:u8|u16|u32|u64|i8|i16|i32|i64))?/,
        /[0-9](?:_?[0-9])*(?:_?(?:u8|u16|u32|u64|i8|i16|i32|i64|f32|f64))?/,
      ),
    ),

    float_literal: _ => token(
      /[0-9](?:_?[0-9])*(?:\.[0-9](?:_?[0-9])*(?:[eE][+-]?[0-9](?:_?[0-9])*)?|[eE][+-]?[0-9](?:_?[0-9])*)(?:_?(?:f32|f64))?/,
    ),

    string_literal: $ => seq(
      '"',
      repeat(choice(
        token.immediate(prec(1, /[^"\\]+/)),
        $.escape_sequence,
      )),
      '"',
    ),

    escape_sequence: _ => token.immediate(seq(
      '\\',
      choice('"', '\\', 'n', 'r', 't', '0', '\''),
    )),
  },
});
