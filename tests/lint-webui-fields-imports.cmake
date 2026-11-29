# fields.ts imports types alone (cadenza-audio #1182). fields.test.ts loads it
# with Node's own TypeScript support, which strips `import type` and
# `export type ... from` but resolves any other module a statement names as
# written -- './x.js', a file only the bundler maps to x.ts -- so a value
# import would fail the test as ERR_MODULE_NOT_FOUND instead of saying why.
#
# Comments are dropped first. Then two reads, each catching what the other
# can't: by line, every line starting `import` must be `import type` (a
# brace or a star may follow `type` unspaced; `import type from` and
# `import type,` import a value named type), and every line starting
# `export` that names a module must be `export type`; and by statement, the
# same of an import or a re-export that wraps over lines or shares one with
# another statement. No dynamic `import(` may appear.
#
#   cmake -DFIELDS=<path to fields.ts> -P lint-webui-fields-imports.cmake
if(NOT DEFINED FIELDS OR NOT EXISTS "${FIELDS}")
    message(FATAL_ERROR "lint-webui-fields-imports: FIELDS='${FIELDS}' is not a file")
endif()
file(READ "${FIELDS}" text)
# CMake lists split on `;` and read brackets: both are made markers first.
string(REPLACE "[" "@lb@" text "${text}")
string(REPLACE "]" "@rb@" text "${text}")
string(REPLACE ";" "@semi@" text "${text}")
# The comments, block and line, dropped.
string(REGEX REPLACE "/\\*([^*]|\\*+[^*/])*\\*+/" " " text "${text}")
string(REGEX REPLACE "//[^\n]*" "" text "${text}")

set(bad "")
# An import or a re-export, its text from its keyword: whether Node strips it.
function(check_statement statement)
    string(STRIP "${statement}" statement)
    if(statement MATCHES "^import")
        if(NOT statement MATCHES "^import[ \t\n]+type[ \t\n{*]"
           OR statement MATCHES "^import[ \t\n]+type([ \t\n]+from[ \t\n'\"]|[ \t\n]*,)")
            set(bad "${bad}\n  ${statement}" PARENT_SCOPE)
        endif()
    elseif(statement MATCHES "^export.*from[ \t\n]*['\"]")
        if(NOT statement MATCHES "^export[ \t\n]+type[ \t\n{*]")
            set(bad "${bad}\n  ${statement}" PARENT_SCOPE)
        endif()
    endif()
endfunction()

# By line: each line starting with a keyword, up to its first `;` if any.
string(REPLACE "\n" ";" lines "${text}")
foreach(line IN LISTS lines)
    if(line MATCHES "^[ \t]*(import|export)([ \t{*'\"]|$)")
        string(REGEX REPLACE "@semi@.*" "" line "${line}")
        check_statement("${line}")
    endif()
endforeach()
# By statement: each from its keyword -- at a line's start or after a `;` --
# to its `;`, over lines.
string(REPLACE "@semi@" "@semi@\n" split "${text}")
string(REGEX MATCHALL "(^|\n)[ \t]*(import|export)[ \t\n{*'\"][^\n@]*(\n[^\n@]*)*@semi@" statements "${split}")
foreach(statement IN LISTS statements)
    string(REPLACE "@semi@" "" statement "${statement}")
    check_statement("${statement}")
endforeach()
if(text MATCHES "(^|[^A-Za-z0-9_$.])import[ \t\n]*\\(")
    string(APPEND bad "\n  a dynamic import(...)")
endif()
if(bad)
    string(REPLACE "@lb@" "[" bad "${bad}")
    string(REPLACE "@rb@" "]" bad "${bad}")
    string(REPLACE "@semi@" ";" bad "${bad}")
    message(FATAL_ERROR "lint-webui-fields-imports: ${FIELDS} imports a value, which "
                        "fields.test.ts cannot load under Node; import types alone, or move "
                        "the value's use out of fields.ts:${bad}")
endif()
message(STATUS "lint-webui-fields-imports: fields.ts imports types alone")
