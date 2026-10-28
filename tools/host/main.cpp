// Host build of the DJINN firmware: runs firmware.ino unmodified, talking
// over stdin/stdout exactly as it would over USB serial.
//   c++ -std=c++17 -O2 -Itools/host -Ifirmware tools/host/main.cpp -o djinn_host
#include "Arduino.h"
#include "firmware.ino"

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setup();
    while (true) loop();
}
