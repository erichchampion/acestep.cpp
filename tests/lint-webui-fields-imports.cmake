# fields.ts imports types alone (cadenza-audio #1182). fields.test.ts loads it
# with Node's own TypeScript support, which strips `import type` and
# `export type ... from` but resolves any other module a statement names as
# written -- './x.js', a file only the bundler maps to x.ts -- so a value
# import would fail the test as ERR_MODULE_NOT_FOUND instead of saying why.
#
# The file is read whole, as statements, not lines: each `import ...;` must be
# `import type` (a brace or a star may follow `type` unspaced), each
# `export ... from '...';` must be `export type`, wherever it wraps, and no
# dynamic `import(` may appear. Several statements on one line are read one
# by one.
#
#   cmake -DFIELDS=<path to fields.ts> -P lint-webui-fields-imports.cmake
if(NOT DEFINED FIELDS OR NOT EXISTS "${FIELDS}")
    message(FATAL_ERROR "lint-webui-fields-imports: FIELDS='${FIELDS}' is not a file")
endif()
file(READ "${FIELDS}" text)
# CMake lists split on `;`: make the source's own a marker first, so each
# statement is one item.
string(REPLACE "[" "@lb@" text "${text}")
string(REPLACE "]" "@rb@" text "${text}")
string(REPLACE ";" "<semi>\n" text "${text}")
string(REGEX MATCHALL "(^|\n)[ \t]*(import|export)[ \t\n{*'\"][^\n<]*(\n[^\n<]*)*<semi>" statements "${text}")
set(bad "")
foreach(statement IN LISTS statements)
    string(STRIP "${statement}" statement)
    string(REPLACE "<semi>" ";" statement "${statement}")
    if(statement MATCHES "^import")
        # `import type from '...'` and `import type, {...}` import a value
        # named `type`, which Node keeps
        if(NOT statement MATCHES "^import[ \t\n]+type[ \t\n{*]" OR statement MATCHES "^import[ \t\n]+type([ \t\n]+from[ \t\n'\"]|[ \t\n]*,)")
            string(APPEND bad "\n  ${statement}")
        endif()
    elseif(statement MATCHES "from[ \t\n]*['\"]")
        if(NOT statement MATCHES "^export[ \t\n]+type[ \t\n{*]")
            string(APPEND bad "\n  ${statement}")
        endif()
    endif()
endforeach()
if(text MATCHES "(^|[^A-Za-z0-9_$.])import[ \t\n]*\\(")
    string(APPEND bad "\n  a dynamic import(...)")
endif()
if(bad)
    string(REPLACE "@lb@" "[" bad "${bad}")
    string(REPLACE "@rb@" "]" bad "${bad}")
    message(FATAL_ERROR "lint-webui-fields-imports: ${FIELDS} imports a value, which "
                        "fields.test.ts cannot load under Node; import types alone, or move "
                        "the value's use out of fields.ts:${bad}")
endif()
message(STATUS "lint-webui-fields-imports: fields.ts imports types alone")
