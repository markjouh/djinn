#pragma once
#include "Arduino.h"

class TwoWire {
public:
    void setSDA(int) {}
    void setSCL(int) {}
    void beginTransmission(int) {}
    int endTransmission() { return 0; }  // pretend the OLED answers
};

inline TwoWire Wire;
