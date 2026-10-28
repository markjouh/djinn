// Headless OLED: every draw call is a no-op.
#pragma once
#include "Adafruit_GFX.h"
#include "Wire.h"

#define SSD1306_SWITCHCAPVCC 0x02
#define WHITE 1

class Adafruit_SSD1306 {
public:
    Adafruit_SSD1306(int, int, TwoWire*, int) {}
    bool begin(int, int) { return true; }
    void clearDisplay() {}
    void display() {}
    void setCursor(int16_t, int16_t) {}
    void setFont(const GFXfont* = nullptr) {}
    void setTextSize(int) {}
    void setTextColor(int) {}
    void setTextWrap(bool) {}
    template <typename T> void print(T) {}
    template <typename T> void println(T) {}
    void getTextBounds(const char* s, int16_t, int16_t,
                       int16_t* x1, int16_t* y1, uint16_t* w, uint16_t* h) {
        *x1 = 0;
        *y1 = 0;
        *w = strlen(s) * 20;
        *h = 28;
    }
};
