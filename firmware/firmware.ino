#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "ArialBold32.h"
#include "game.h"

// djinn v1 board (Waveshare RP2350-Zero); every button pulls its pin to GND.
#define BTN_YES  27
#define BTN_NO   26
#define BTN_UNDO 28
#define BTN_SKIP 29
#define OLED_SDA 4
#define OLED_SCL 5
#define OLED_ADDR 0x3C

const uint8_t buttons[] = {BTN_YES, BTN_NO, BTN_SKIP, BTN_UNDO};
const char button_keys[] = {'y', 'n', 's', 'u'};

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

bool oled_found = false;
unsigned long next_oled_check = 0;

bool oled_answers() {
    Wire.beginTransmission(OLED_ADDR);  // the display library ignores I2C errors, so ask directly
    return Wire.endTransmission() == 0;
}

// A loose OLED joint can make contact later, so until the screen answers, look for it
// once a second and set it up as soon as it does.
void oled_check() {
    if (oled_found || millis() < next_oled_check) return;
    next_oled_check = millis() + 1000;
    if (!oled_answers()) return;
    display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
    display.setTextColor(WHITE);
    display.setTextWrap(false);
    oled_found = true;
    Serial.println("(OLED connected)");
}

// Input is 'y', 'n', 's' (skip) or 'u' (undo), from a button or over serial
// ('?' also means skip). Other serial bytes are ignored.
bool check_input(char* result) {
    oled_check();
    for (uint8_t i = 0; i < sizeof(buttons); i++) {
        if (!digitalRead(buttons[i])) {
            while (!digitalRead(buttons[i])) delay(10);  // one press, one answer
            delay(30);
            *result = button_keys[i];
            return true;
        }
    }
    if (Serial.available()) {
        char c = tolower(Serial.read());
        if (c == '?') c = 's';
        if (c == 'y' || c == 'n' || c == 's' || c == 'u') {
            *result = c;
            return true;
        }
    }
    return false;
}

bool any_button_down() {
    for (uint8_t i = 0; i < sizeof(buttons); i++) {
        if (!digitalRead(buttons[i])) return true;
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

char wait_input() {
    char c;
    while (!check_input(&c)) delay(10);
    return c;
}

void setup() {
    Serial.begin(115200);
    // Give a USB serial monitor a moment to attach, but don't wait for one:
    // on battery there is no host and the game has to start anyway.
    unsigned long start = millis();
    while (!Serial && millis() - start < 1500) delay(10);

    for (uint8_t i = 0; i < sizeof(buttons); i++) pinMode(buttons[i], INPUT_PULLUP);

    Wire.setSDA(OLED_SDA);
    Wire.setSCL(OLED_SCL);
    display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
    oled_found = oled_answers();
    if (!oled_found) {
        Serial.println("(no OLED found at I2C 0x3C on SDA=GP4, SCL=GP5; will keep looking)");
    }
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
    Serial.println("Think of an object. Answer y/n (? to skip, u to undo).");
    Serial.println();
    init_tables();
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

// Take back the last answer, skip or "no" to a guess; the next move re-asks it.
void undo() {
    if (undo_move()) {
        Serial.println("Undo");
        oled_show("Undo");
    } else {
        Serial.println("Nothing to undo");
        oled_show("Nothing to undo");
    }
    delay(500);
}

// Guess the leading object. Returns true when the game is over.
bool play_guess() {
    uint16_t top = top_object();
    show_guess(object_names[top]);

    char r;
    do r = wait_input(); while (r == 's');  // a guess can't be skipped
    if (r == 'u') {
        undo();
        return false;
    }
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
        delay(2000);
        return true;
    }

    Serial.println("No");
    reject_guess(top);
    if (num_asked > MAX_QUESTIONS) {
        Serial.println("I couldn't get it.");

        oled_clear();
        display.setFont();
        display.setTextSize(1);
        display.setCursor(0, 4);
        display.println("I couldn't");
        display.print("figure it out!");
        display.display();
        delay(2000);
        return true;
    }
    if (!should_guess()) {
        Serial.println("Hmm, let me keep asking...");
        oled_show("Hmm...\nLet me keep asking.");
        delay(1000);
    }
    return false;
}

// One move: a guess if the engine is confident (or out of moves), otherwise
// a question. Returns true when the game is over.
bool play_move() {
    if (should_guess()) return play_guess();

    uint16_t q = pick_question();
    char c;
    show_question(q, &c);
    delay(200);

    if (c == 'u') {
        undo();
    } else if (c == 's') {
        Serial.println("Skip");
        skip_question(q);
    } else {
        Serial.println(c == 'y' ? "Yes" : "No");
        apply_answer(q, c == 'y' ? 1 : 0);
    }
    return false;
}

void loop() {
    static bool game_over = false;

    if (!game_over) {
        game_over = play_move();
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
        while (Serial.available()) Serial.read();  // e.g. the newline after the last answer
        while (!Serial.available() && !any_button_down()) delay(10);
        while (any_button_down()) delay(10);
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
        Serial.println("Think of an object. Answer y/n (? to skip, u to undo).");
        Serial.println();
        reset_game();
        game_over = false;
    }
}
