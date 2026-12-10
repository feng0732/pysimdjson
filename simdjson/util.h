#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <vector>
#include <cstdint>
#include "simdjson.h"

#ifndef _PY_SIMDJSON_ERRORS
#define _PY_SIMDJSON_ERRORS
    // Keep the file buffer local: the document owns all parsed values, and
    // the parser need not retain a second, input-sized allocation.
    inline simdjson::dom::element load_document(
        simdjson::dom::parser &parser, simdjson::dom::document &document,
        std::string_view path
    ) {
        auto input = simdjson::padded_string::load(path).value();
        return parser.parse_into_document(
            document, input.data(), input.size(), false
        ).value();
    }

    void simdjson_error_handler();
    void simdjson_ondemand_error_handler();
    template<typename T>
    void * flatten_array(simdjson::dom::array src, size_t *size);

    template<typename T>
    void _flatten_array(T ** buffer, simdjson::dom::array src) {
        for (simdjson::dom::element field : src) {
            if (field.type() == simdjson::dom::element_type::ARRAY) {
                _flatten_array<T>(buffer, field);
            } else {
                **buffer = (T)field;
                (*buffer)++;
            }
        }
    }

    template<typename T>
    void * flatten_array(simdjson::dom::array src, size_t *size) {
        // This will over-allocate if the array is not flat, since array starts
        // and ends each count as a slot on their own. However, this prevents
        // us from having to grow whenever we find a new child array.
        T * data = (T*)PyMem_Malloc(sizeof(T) * (src.number_of_slots() / 2));
        T * start = data;
        if (!data) return NULL;

        try {
            _flatten_array<T>(&start, src);
        } catch(...) {
            PyMem_Free(data);
            throw;
        }

        *size = (char*)start - (char*)data;
        // TODO: Realloc if too large
        return (void*)data;
    }

    // This exists as a workaround to Cython 0.29 apparently not supporting
    // overloading "atomic_ptr& operator=(T*)" on atomic_ptr, meaning we
    // can't assign an implementation to the pointer. I'm probably just
    // using it wrong :)
    inline void set_active_implementation(const simdjson::implementation *t) {
        simdjson::get_active_implementation() = t;
        return;
    }

namespace pysimdjson {
// Compact O(1) index over an array's immediate children.
//
// simdjson's dom::array::at(i) walks the tape from the first child on every
// call, so repeated subscript access (and negative indices, which normalize to
// a large positive one) is quadratic. ArrayIndex records the tape word index
// of every child's header during a single sequential scan; each later lookup
// reconstructs the native element handle in O(1). Storage is one uint32_t per
// child (at most 4 bytes/element). The table owns no document state: the
// Cython Array proxy keeps its _Document owner alive, and the array handle
// passed to element_at() references that same document.
class ArrayIndex {
public:
    explicit ArrayIndex(simdjson::dom::array source) {
        positions_.reserve(source.size());
        for (simdjson::dom::element child : source) {
            positions_.push_back(static_cast<uint32_t>(child.tape_index()));
        }
    }

    size_t size() const noexcept { return positions_.size(); }

    simdjson::dom::element element_at(simdjson::dom::array source, size_t index) const {
        return source.element_at_tape_index(positions_[index]).value();
    }

private:
    std::vector<uint32_t> positions_;
};
} // namespace pysimdjson
#endif
