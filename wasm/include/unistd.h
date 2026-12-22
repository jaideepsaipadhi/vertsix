#pragma once
#define _SC_NPROCESSORS_ONLN 0
static inline long sysconf(int name) { (void)name; return 1; }
