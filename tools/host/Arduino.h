// Minimal Arduino shim so firmware.ino builds and runs on a desktop.
// Serial is stdin/stdout; buttons read as released; delays are instant.
#pragma once
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <unistd.h>

#define PROGMEM
#define HIGH 1
#define LOW 0
#define INPUT_PULLUP 2

inline void delay(unsigned long) {}
inline unsigned long millis() { return 0; }
inline void pinMode(int, int) {}
inline int digitalRead(int) { return HIGH; }  // pulled up = not pressed

class HostSerial {
    int next = -1;

public:
    void begin(long) {}
    explicit operator bool() const { return true; }

    // Like the real thing, returns 0 when nothing is waiting - after checking
    // for up to 10 ms, so the firmware's polling loops don't spin. The process
    // exits when stdin closes.
    int available() {
        if (next < 0) {
            fd_set fds;
            FD_ZERO(&fds);
            FD_SET(0, &fds);
            timeval wait = {0, 10000};
            if (select(1, &fds, nullptr, nullptr, &wait) <= 0) return 0;
            unsigned char c;
            if (::read(0, &c, 1) <= 0) exit(0);
            next = c;
        }
        return 1;
    }
    int peek() { return available() ? next : -1; }
    int read() {
        if (!available()) return -1;
        int c = next;
        next = -1;
        return c;
    }

    void print(const char* s) { fputs(s, stdout); }
    void print(char c) { putchar(c); }
    void print(int n) { printf("%d", n); }
    void println() { putchar('\n'); }
    template <typename T> void println(T v) { print(v); println(); }
};

inline HostSerial Serial;
