#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "ArialBold32.h"
#include "game.h"

#define BTN_YES 14
#define BTN_NO  15

Adafruit_SSD1306 display(128, 32, &Wire, -1);

void oled_clear() {
    display.clearDisplay();
    display.setCursor(0, 0);
}

void oled_show(const char* text) {
    oled_clear();
    display.setFont();
    display.setTextSize(1);
    display.println(text);
    display.display();
}

int16_t measure_text(const char* text) {
    int16_t x1, y1;
    uint16_t w, h;
    display.setFont(&ArialBold32);
    display.setTextSize(1);
    display.getTextBounds(text, 0, 0, &x1, &y1, &w, &h);
    return (int16_t)w;
}

bool check_input(char* result) {
    if (!digitalRead(BTN_YES))  { *result = 'y'; return true; }
    if (!digitalRead(BTN_NO))   { *result = 'n'; return true; }
    if (Serial.available()) {
        char c = tolower(Serial.peek());
        if (c == 'y' || c == 'n') { *result = Serial.read(); return true; }
        Serial.read();
    }
    return false;
}

void scroll_text(const char* text, char* result) {
    int16_t text_width = measure_text(text);
    int16_t gap = 80;
    int16_t cycle = text_width + gap;
    int16_t x = 128;

    while (true) {
        if (check_input(result)) return;

        display.clearDisplay();
        display.setFont(&ArialBold32);
        display.setTextSize(1);

        display.setCursor(x, 28);
        display.print(text);

        display.setCursor(x + cycle, 28);
        display.print(text);

        display.display();
        x -= 3;
        if (x <= -text_width) x += cycle;
        delay(30);
    }
}

char wait_yn() {
    delay(200);
    while (true) {
        if (!digitalRead(BTN_YES))  return 'y';
        if (!digitalRead(BTN_NO))   return 'n';
        if (Serial.available()) {
            char c = tolower(Serial.read());
            if (c == 'y' || c == 'n') return c;
        }
    }
}

void setup() {
    Serial.begin(115200);
    while (!Serial) delay(10);

    pinMode(BTN_YES, INPUT_PULLUP);
    pinMode(BTN_NO, INPUT_PULLUP);

    Wire.setSDA(4);
    Wire.setSCL(5);
    display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
    display.setTextColor(WHITE);
    display.setTextWrap(false);

    oled_clear();
    display.setTextSize(2);
    display.setCursor(0, 0);
    display.println("DJINN");
    display.setTextSize(1);
    display.print("Think of an object");
    display.display();

    Serial.println("=== DJINN - 20 Questions ===");
    Serial.println("Think of an object. Answer y/n.");
    Serial.println();
    reset_game();
}

void show_question(uint16_t q, char* answer) {
    Serial.print("Q");
    Serial.print(num_asked + 1);
    Serial.print(": ");
    Serial.println(question_texts[q]);
    Serial.print("> ");

    oled_clear();
    display.setFont();
    display.setTextSize(2);
    display.setCursor(0, 8);
    display.print("Q");
    display.print(num_asked + 1);
    display.print("/");
    display.print(MAX_QUESTIONS);
    display.display();
    delay(800);

    scroll_text(question_texts[q], answer);
}

void show_guess(const char* name) {
    oled_clear();
    display.setFont();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("I think it's...");
    display.setTextSize(2);
    display.setCursor(0, 16);
    display.print(name);
    display.display();

    Serial.println();
    Serial.print("I think it's: ");
    Serial.println(name);
    Serial.println("Was I right? (y/n)");
    Serial.print("> ");
}

void play_round() {
    uint16_t q = pick_question();
    char c;
    show_question(q, &c);

    delay(200);
    Serial.println(c == 'y' ? "Yes" : "No");
    apply_answer(q, c == 'y' ? 1 : 0);

    if (should_guess()) {
        uint16_t top = best_guess();
        show_guess(object_names[top]);

        char r = wait_yn();
        if (r == 'y') {
            Serial.println("Yes");
            Serial.print("Got it in ");
            Serial.print(num_asked);
            Serial.println(" questions!");

            oled_clear();
            display.setFont();
            display.setTextSize(2);
            display.setCursor(0, 0);
            display.print("Got it!");
            display.setTextSize(1);
            display.setCursor(0, 24);
            display.print("in ");
            display.print(num_asked);
            display.print(" questions");
            display.display();
        } else {
            Serial.println("No");
            if (num_asked < MAX_QUESTIONS) {
                Serial.println("Hmm, let me keep asking...");
                oled_show("Hmm...\nLet me keep asking.");
                delay(1000);
                return;
            } else {
                Serial.println("I couldn't get it.");

                oled_clear();
                display.setFont();
                display.setTextSize(1);
                display.setCursor(0, 4);
                display.println("I couldn't");
                display.print("figure it out!");
                display.display();
            }
        }
        delay(2000);
        num_asked = MAX_QUESTIONS;
    }
}

void loop() {
    static bool game_over = false;

    if (!game_over) {
        if (num_asked < MAX_QUESTIONS) {
            play_round();
        } else {
            game_over = true;
        }
    } else {
        oled_clear();
        display.setFont();
        display.setTextSize(1);
        display.setCursor(0, 4);
        display.println("Press any button");
        display.print("to play again");
        display.display();

        Serial.println();
        Serial.println("Press any button for a new game...");
        while (!Serial.available() && digitalRead(BTN_YES) && digitalRead(BTN_NO)) delay(10);
        delay(200);
        while (Serial.available()) Serial.read();

        oled_clear();
        display.setFont();
        display.setTextSize(2);
        display.setCursor(0, 0);
        display.println("DJINN");
        display.setTextSize(1);
        display.print("Think of an object");
        display.display();

        Serial.println();
        Serial.println("=== NEW GAME ===");
        Serial.println("Think of an object. Answer y/n.");
        Serial.println();
        reset_game();
        game_over = false;
    }
}
