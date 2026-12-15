// Compiles the Nuklear GUI library and its GLFW + old-style OpenGL backend.
// Kept in a C file of its own: Nuklear is a C library.
#include "nuklear_config.h"

#define NK_IMPLEMENTATION
#define NK_GLFW_GL2_IMPLEMENTATION
#define NK_BUTTON_TRIGGER_ON_RELEASE

#include <GLFW/glfw3.h>
#include "nuklear.h"
#include "nuklear_glfw_gl2.h"
