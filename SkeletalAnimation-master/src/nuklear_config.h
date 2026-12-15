// Settings for the Nuklear GUI library (lib/glfw/deps/nuklear.h, which ships
// with GLFW). Included by both the C file that compiles the library and by
// main.cpp, so the two always agree on the library's types.
#pragma once

#define NK_INCLUDE_FIXED_TYPES
#define NK_INCLUDE_STANDARD_IO
#define NK_INCLUDE_STANDARD_VARARGS
#define NK_INCLUDE_DEFAULT_ALLOCATOR
#define NK_INCLUDE_VERTEX_BUFFER_OUTPUT
#define NK_INCLUDE_FONT_BAKING
#define NK_INCLUDE_DEFAULT_FONT
