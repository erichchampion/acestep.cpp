# A webui source that a test loads under Node imports types alone: fields.ts
# (fields.test.ts, cadenza-audio #1182) and runs.ts (runs.test.ts, #1344).
# The test loads it with Node's own TypeScript support, which strips `import type` and
# `export type ... from` but resolves any other module a statement names as
# written -- './x.js', a file only the bundler maps to x.ts -- so a value
# import would fail the test as ERR_MODULE_NOT_FOUND instead of saying why.
#
# Read as code: each string literal made a placeholder and each comment
# blanked, in one left-to-right pass, so a "//" or a "/*" in a string hides
# nothing and a "from" in one is no re-export (cadenza-audio #1338). Then by
# statement, each ending at its `;`, where the next `import` or `export`
# starts a line, or where one follows a block's `}` (#1344): every `import` must be `import type` (a brace or a star may
# follow `type` unspaced; `import type from` and `import type,` import a
# value named type), every `export ... from '...'` must be `export type`, and
# no dynamic `import(` may appear outside a plain string -- a template's text
# is read with its ${...}, so its prose saying "import(" is a false alarm, a
# rewording away. A self-check of these rules runs first.
#
#   cmake -DSOURCE=<path to fields.ts or runs.ts> -P lint-webui-node-imports.cmake

# `var`'s TypeScript as code: every string literal ('', "" or ``) made
# @str@, every comment a space -- one regex of the four, so whichever starts
# first is taken whole -- and the brackets and semicolons CMake's lists read
# made markers.
function(code_only var)
    set(text "${${var}}")
    string(REPLACE "[" "@lb@" text "${text}")
    string(REPLACE "]" "@rb@" text "${text}")
    string(REPLACE ";" "@semi@" text "${text}")
    string(REGEX REPLACE "\"([^\"\\\\\n]|\\\\.)*\"|'([^'\\\\\n]|\\\\.)*'|`([^`\\\\]|\\\\.)*`|/\\*([^*]|\\*+[^*/])*\\*+/|//[^\n]*"
                         "@q@\\0@q@" text "${text}")
    # what the one pass matched, each told apart by its first characters:
    # a comment becomes a space, a string the placeholder
    string(REGEX REPLACE "@q@/\\*([^@]|@[^q]|@q[^@])*@q@" " " text "${text}")
    string(REGEX REPLACE "@q@//[^\n]*@q@" " " text "${text}")
    # the code with its template literals kept, comments and plain strings
    # gone: a template's ${...} is code, where a dynamic import can sit, and
    # a plain string's "import(" is text (cadenza-audio #1338, #1344)
    string(REGEX REPLACE "@q@['\"]([^@]|@[^q]|@q[^@])*@q@" "@str@" kept "${text}")
    string(REPLACE "@q@" "" kept "${kept}")
    set(${var}_with_strings "${kept}" PARENT_SCOPE)
    string(REGEX REPLACE "@q@([^@]|@[^q]|@q[^@])*@q@" "@str@" text "${text}")
    set(${var} "${text}" PARENT_SCOPE)
endfunction()

# The statements of code_only'd `text` that import or re-export a value,
# listed in `out` (empty when none), one per line.
function(value_imports text with_strings out)
    set(bad "")
    if(with_strings MATCHES "(^|[^A-Za-z0-9_$.])import[ \t\n]*\\(")
        string(APPEND bad "\n  a dynamic import(...)")
    endif()
    # a statement ends at its `;`, or where the next import or export starts
    # a line
    string(REGEX REPLACE "\n([ \t]*(import([ \t\n{*]|@str@|$)|export[^A-Za-z0-9_$.:=,)]))" "@semi@\n\\1" text "${text}")
    # ...or where one follows a block's `}` on its line, with no `;` between
    # (cadenza-audio #1344)
    string(REGEX REPLACE "}([ \t]*(import([ \t\n{*]|@str@)|export[ \t\n{*]))" "}@semi@\\1" text "${text}")
    string(REPLACE "@semi@" ";" statements "${text}")
    foreach(statement IN LISTS statements)
        string(STRIP "${statement}" statement)
        if(statement MATCHES "^import([ \t\n{*]|@str@|$)")
            if(NOT statement MATCHES "^import[ \t\n]+type[ \t\n{*]"
               OR statement MATCHES "^import[ \t\n]+type([ \t\n]+from([ \t\n]|@str@)|[ \t\n]*,)")
                string(APPEND bad "\n  ${statement}")
            endif()
        elseif(statement MATCHES "^export[^A-Za-z0-9_$]" AND statement MATCHES "[ \t\n}*]from[ \t\n]*@str@")
            if(NOT statement MATCHES "^export[ \t\n]+type[ \t\n{*]")
                string(APPEND bad "\n  ${statement}")
            endif()
        endif()
    endforeach()
    string(REPLACE "@lb@" "[" bad "${bad}")
    string(REPLACE "@rb@" "]" bad "${bad}")
    set(${out} "${bad}" PARENT_SCOPE)
endfunction()

# A second net, on the raw lines: one that is plainly a value import or
# re-export on its own -- `import {`, `import *`, `import '...'`, `import x
# from` or `import x,`, `export {...} from '...'`, `export * from '...'`, not
# `import type` or `export type`. A quote or backtick in a regex literal
# starts a string the read as code can't tell from one, which could hide
# what follows it; such a line is still seen here. A line of a comment or a
# string that reads so is the one false alarm; the read as code alone sees
# an import that wraps, or one after other code on its line.
function(raw_value_imports text out)
    string(REPLACE ";" "@semi@" text "${text}")
    string(REPLACE "[" "@lb@" text "${text}")
    string(REPLACE "]" "@rb@" text "${text}")
    string(REPLACE "\n" ";" lines "${text}")
    set(bad "")
    foreach(line IN LISTS lines)
        if(line MATCHES "^[ \t]*import([ \t]*({|\\*|'|\")|[ \t]+[A-Za-z_$][A-Za-z0-9_$]*[ \t]*(,|from[ \t'\"]))"
           AND NOT line MATCHES "^[ \t]*import[ \t]+type[ \t{*]"
           OR line MATCHES "^[ \t]*import[ \t]+type([ \t]+from[ \t'\"]|[ \t]*,)"
           OR (line MATCHES "^[ \t]*export[ \t]*({[^}]*}|\\*)[ \t]*(as[ \t]+[A-Za-z_$][A-Za-z0-9_$]*[ \t]*)?from[ \t]*['\"]"))
            string(APPEND bad "\n  ${line}")
        endif()
    endforeach()
    string(REPLACE "@lb@" "[" bad "${bad}")
    string(REPLACE "@rb@" "]" bad "${bad}")
    string(REPLACE "@semi@" ";" bad "${bad}")
    set(${out} "${bad}" PARENT_SCOPE)
endfunction()

# The self-check: each sample read as it must be, value imports found and
# none seen where there are none.
set(good_text [=[import type { A } from './a.js';
----
import type{ A } from './a.js';
----
export type { T } from './types.js';
----
export type {
	T
} from './types.js';
----
export function f(a: number[]): number {
	return a[0];
}
----
// import { x } from './y.js';
export const z = 1;
----
/* import { x } from './y.js'; */
export const z = 1;
----
// the import (of nothing)
export const z = 1;
----
const s = 'imported from x';
----
export function f() {
	return 'read from' + 'x';
}
----
export const u = 'http://a';
----
import.meta.dirname;
----
const a = 1; import.meta.url;
----
import type
	{ A } from './a.js';
----
/*
 import the thing
*/
export const y = 1;
----
const help = `
import x
`;
----
/*
 important, see below
*/
export const y = 1;
----
const K = {
	import: 1,
	b: 2
};
----
function f() {} export const z = 1;
----
export const msg = 'no import(here)';]=])
set(bad_text [=[import{ x } from './y.js';
----
export { x } from './y.js';
----
export {
	x,
	y
} from './y.js';
----
export * from './y.js';
----
import './side.js';
----
import type { A } from './t.js'; import { b } from './x.js';
----
const m = await import('./x.js');
----
import { x } from './x.js'
export function f(): Promise<void> { return g(); }
----
export const a = 1;
import { x } from './x.js'
----
import type from './x.js';
----
import type, { A } from './x.js';
----
const u = 'http://a'; import { x } from './x.js';
----
const r = '/*';
import { x } from './x.js';
----
export {
	a
} from '@x/y.js';
----
export {
	a
} from './y.js'
----
export { x } from './y.js'
const z = 1;
----
export * from './y.js'
function f() {}
----
export * from './y.js' with { type: 'json' };
----
import type from'./x.js';
----
const re = /`/;
export { x } from './y.js';
const t = `a`;
----
const t = `${await import('./x.js')}`;
----
function f() {} import { x } from './y.js';
----
function g() {} export { y } from './y.js';
----
function f() {} import
	{ x } from "./y.js";]=])
# The samples, one string each kind, `----` lines between them: their
# semicolons made markers before they are split, as CMake lists split there.
foreach(kind good bad)
    string(REPLACE ";" "@semi@" text "${${kind}_text}")
    string(REPLACE "[" "@lb@" text "${text}")
    string(REPLACE "]" "@rb@" text "${text}")
    string(REPLACE "\n----\n" ";" ${kind}_samples "${text}")
endforeach()
# every sample split apart as written: a semicolon unmarked would split one
list(LENGTH good_samples n_good)
list(LENGTH bad_samples n_bad)
if(NOT n_good EQUAL 20 OR NOT n_bad EQUAL 24)
    message(FATAL_ERROR "lint self-check: ${n_good} good and ${n_bad} bad samples, want 20 and 24")
endif()
foreach(kind good bad)
    foreach(sample IN LISTS ${kind}_samples)
        string(REPLACE "@lb@" "[" sample "${sample}")
        string(REPLACE "@rb@" "]" sample "${sample}")
        string(REPLACE "@semi@" ";" sample_shown "${sample}")
        set(code "${sample}")
        code_only(code)
        value_imports("${code}" "${code_with_strings}" found)
        string(REPLACE "@semi@" ";" raw "${sample}")
        raw_value_imports("${raw}" raw_found)
        string(APPEND found "${raw_found}")
        if((kind STREQUAL "good" AND NOT found STREQUAL "") OR (kind STREQUAL "bad" AND found STREQUAL ""))
            message(FATAL_ERROR "lint self-check: a ${kind} sample read wrong:\n${sample_shown}\nfound:${found}")
        endif()
    endforeach()
endforeach()

if(NOT DEFINED SOURCE OR NOT EXISTS "${SOURCE}")
    message(FATAL_ERROR "lint-webui-node-imports: SOURCE='${SOURCE}' is not a file")
endif()
# the file read, and the test that loads it under Node, named in what's said:
# fields.ts and fields.test.ts, runs.ts and runs.test.ts (#1344)
get_filename_component(name "${SOURCE}" NAME)
get_filename_component(stem "${SOURCE}" NAME_WE)
file(READ "${SOURCE}" text)
set(raw_text "${text}")
code_only(text)
value_imports("${text}" "${text_with_strings}" bad)
raw_value_imports("${raw_text}" raw_bad)
string(APPEND bad "${raw_bad}")
if(NOT bad STREQUAL "")
    message(FATAL_ERROR "lint-webui-node-imports: ${SOURCE} imports a value, which "
                        "${stem}.test.ts cannot load under Node; import types alone, or move "
                        "the value's use out of ${name} (a string shown as @str@):${bad}")
endif()
message(STATUS "lint-webui-node-imports: ${name} imports types alone")
