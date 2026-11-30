; Base identifier fallback & naming conventions (must precede specific rules)
(identifier) @variable

((identifier) @type
  (#match? @type "^[A-Z][a-zA-Z0-9_]*$"))

((identifier) @constant
  (#match? @constant "^[A-Z][A-Z0-9_]+$"))

; Comments
(line_comment) @comment
(block_comment) @comment

; Literals
(int_literal) @number
(float_literal) @number
(boolean_literal) @boolean
(string_literal) @string
(escape_sequence) @string.escape

; Attributes
(attribute
  "@" @punctuation.special
  name: (_) @attribute)

(meta_kv
  key: (_) @property)

; Declarations & Definitions
(source_file
  name: (path (_) @module))

(use_declaration
  path: (path (_) @module))

(const_declaration
  name: (_) @constant)

(struct_declaration
  name: (_) @type)

(enum_declaration
  name: (_) @type)

(enum_variant
  name: (_) @constant)

(tag_declaration
  name: (_) @type)

(relation_declaration
  name: (_) @type)

(component_declaration
  name: (_) @type)

(resource_declaration
  name: (_) @type)

(event_declaration
  name: (_) @type)

(message_declaration
  name: (_) @type)

(state_declaration
  name: (_) @type)

(substate_declaration
  name: (_) @type
  parent: (path (_) @type))

(state_variant
  name: (_) @constant)

(fsm_declaration
  name: (_) @type)

(fsm_transition
  from: (_) @constant
  to: (_) @constant)

(schedule_declaration
  target: (schedule_ref
    name: (_) @type))

(schedule_group
  name: (_) @type)

(sys_declaration
  name: _ @function)

(fn_declaration
  name: _ @function)

(prefab_declaration
  name: (_) @type)

(extern_declaration
  "fn"
  name: (path (_) @function))

(extern_declaration
  kind: "sys"
  (path (_) @function))

(extern_declaration
  kind: ["component" "resource" "event" "message"]
  (path (_) @type))

; Fields, Properties & Parameters
(field_declaration
  name: _ @property)

(field_expression
  field: _ @property)

(field_initializer
  field: _ @property)

(field_pattern
  field: _ @property)

(parameter
  name: _ @variable.parameter)

(sys_param
  name: (_) @variable.parameter
  type: (path (_) @type))

(observer_target_param
  name: (_) @variable.parameter)

(observer_declaration
  event_param: (_) @variable.parameter)

(observer_declaration
  component: (path (_) @type))

(observer_declaration
  event: (path (_) @type))

(query_term
  name: _ @variable.parameter
  component: (path (_) @type))

(closure
  param: (_) @variable.parameter)

(spawn_batch_statement
  param: (_) @variable.parameter)

(fsm_transition
  param: (_) @variable.parameter)

; Types & Constructors
(type
  (path (_) @type))

(require_clause
  (path (_) @type))

(component_init_entry
  component: (path (_) @type))

(prefab_spread_entry
  prefab: (path (_) @type))

(struct_expression
  name: (path (_) @type))

(struct_pattern
  name: (path (_) @type))

(chain_op
  component: (path (_) @type))

(chain_op
  relation: (path (_) @type))

(messages_source
  message: (path (_) @type))

(remove_statement
  (path (_) @type))

(relation_statement
  relation: (path (_) @type))

(option_type
  "Option" @type.builtin)

(inline_str_type
  "InlineStr" @type.builtin)

; Calls & Fluent Methods
(call_expression
  function: (path (_) @function))

(call_expression
  function: (field_expression
    field: (_) @function.method))

(chain_op
  op: _ @function.method)

(chain_op
  op: "spawn"
  param: (_) @variable.parameter)

(log_statement
  macro: _ @function.macro)

(assert_statement
  macro: _ @function.macro)

; Built-in Math Intrinsics
((call_expression
  function: (path (identifier) @function.builtin))
  (#any-of? @function.builtin
    "sin" "cos" "tan" "asin" "acos" "atan" "atan2"
    "sqrt" "abs" "min" "max" "clamp" "mix" "lerp"
    "length" "normalize" "dot" "cross"
    "floor" "ceil" "round" "fract" "pow" "exp" "log"))

; Built-in Scalar, Vector, Quaternion & Matrix Types
((identifier) @type.builtin
  (#any-of? @type.builtin
    "bool" "u8" "i8" "u16" "i16" "u32" "i32" "u64" "i64" "f32" "f64"
    "vec2" "vec3" "vec4" "quat" "mat4"
    "Entity" "StrView" "AssetId"))

; Built-in Option Variants
(some_expression "Some" @constant.builtin)
(some_pattern "Some" @constant.builtin)
(none_expression) @constant.builtin
(none_pattern) @constant.builtin

; Hard Keywords
[
  "module"
  "use"
  "extern"
  "const"
  "struct"
  "enum"
  "component"
  "tag"
  "resource"
  "state"
  "substate"
  "fsm"
  "relation"
  "event"
  "message"
  "schedule"
  "sys"
  "on"
  "fn"
  "let"
  "mut"
  "if"
  "else"
  "for"
  "in"
  "match"
  "return"
  "break"
  "continue"
  "as"
  "spawn"
  "spawn_batch"
  "set_state"
  "once"
  "while"
  "loop"
] @keyword

; Contextual Keywords (matched strictly in keyword positions)
(require_clause "require" @keyword)
(substate_declaration "of" @keyword)
(extern_declaration "entity" @keyword)
(extern_declaration "opaque" @keyword)
(event_declaration "entity" @keyword)
(fsm_declaration "entity" @keyword)
(fsm_hook kind: _ @keyword)
(fsm_transition ["transition" "when" "do"] @keyword)
(schedule_modifier ["before" "after" "when"] @keyword)
(schedule_group kind: _ @keyword)
(schedule_once phase: _ @keyword)
(children_block "children" @keyword)
(prefab_declaration "prefab" @keyword)
(in_state_expression "in_state" @keyword)
(query_source "query" @keyword)
(messages_source "messages" @keyword)
(insert_statement "insert" @keyword)
(remove_statement "remove" @keyword)
(despawn_statement "despawn" @keyword)
(relation_statement ["add_relation" "remove_relation"] @keyword)
(trigger_statement "trigger" @keyword)
(send_statement "send" @keyword)
(stop_propagation_statement "stop_propagation" @function.builtin)
(component_init_entry "observe" @keyword)
(component_init_entry handler: (path (_) @function))
(observer_declaration kind: _ @keyword)
(observer_target_param "Entity" @type.builtin)
(query_term "Entity" @type.builtin)

; Operators
[
  "+"
  "-"
  "*"
  "/"
  "%"
  "=="
  "!="
  "<"
  "<="
  ">"
  ">="
  "&&"
  "||"
  "!"
  "~"
  "&"
  "|"
  "^"
  "<<"
  ">>"
  "="
  "+="
  "-="
  "*="
  "/="
  "%="
  "&="
  "|="
  "^="
  "<<="
  ">>="
  ".."
  "..="
  "->"
  "=>"
] @operator

; Punctuation
[
  ","
  "."
  ":"
  ";"
  "::"
] @punctuation.delimiter

[
  "("
  ")"
  "["
  "]"
  "{"
  "}"
] @punctuation.bracket

(option_type ["<" ">"] @punctuation.bracket)
(inline_str_type ["<" ">"] @punctuation.bracket)
(messages_source ["<" ">"] @punctuation.bracket)
(chain_op ["<" ">"] @punctuation.bracket)
(remove_statement ["<" ">"] @punctuation.bracket)
(relation_statement ["<" ">"] @punctuation.bracket)
(observer_declaration ["<" ">"] @punctuation.bracket)

[
  "@"
  "?"
] @punctuation.special
