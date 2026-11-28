# fields.ts imports types alone (cadenza-audio #1182). fields.test.ts loads it
# with Node's own TypeScript support, which strips `import type` but resolves
# a value import's './x.js' as written -- a file only the bundler maps to
# x.ts -- so a value import would fail the test as ERR_MODULE_NOT_FOUND
# instead of saying why. Each line starting `import` must be `import type`.
#
#   cmake -DFIELDS=<path to fields.ts> -P lint-webui-fields-imports.cmake
if(NOT DEFINED FIELDS OR NOT EXISTS "${FIELDS}")
    message(FATAL_ERROR "lint-webui-fields-imports: FIELDS='${FIELDS}' is not a file")
endif()
file(STRINGS "${FIELDS}" lines REGEX "^[ \t]*import[ \t]")
set(bad "")
foreach(line IN LISTS lines)
    if(NOT line MATCHES "^[ \t]*import[ \t]+type[ \t]")
        string(APPEND bad "\n  ${line}")
    endif()
endforeach()
if(bad)
    message(FATAL_ERROR "lint-webui-fields-imports: ${FIELDS} imports a value, which "
                        "fields.test.ts cannot load under Node; import types alone, or move "
                        "the value's use out of fields.ts:${bad}")
endif()
message(STATUS "lint-webui-fields-imports: fields.ts imports types alone")
