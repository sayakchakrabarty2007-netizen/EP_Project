#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>

// OLED Display Configuration
#define i2c_Address 0x3C   // Verified by I2C scanner
#define SCREEN_WIDTH 128   // OLED display width in pixels
#define SCREEN_HEIGHT 64   // OLED display height in pixels
#define OLED_RESET -1      // Reset pin (-1 if sharing Arduino reset pin)

Adafruit_SH1106G display = Adafruit_SH1106G(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// Motor Control Pins
const int ENA = 9;   // PWM Pin for speed control
const int IN1 = 8;   // Motor Direction Pin 1
const int IN2 = 6;   // Motor Direction Pin 2

// Control Variables
int currentSpeed = 200;       // Starting speed setpoint (tuned for 200)
bool isForward = true;        // Direction flag
float simulatedRPM = 0;
bool oledFound = false;       // OLED status flag

// Timing for smooth display refresh
unsigned long previousMillis = 0;
const long interval = 500;    // Update OLED and RPM simulation every 0.5s

void setup() {
  Serial.begin(9600);

  // Initialize Wire with a 3ms hardware timeout (prevents all I2C lockups)
  Wire.begin();
  Wire.setWireTimeout(3000, true);

  // Initialize the SH110X OLED Display
  if (!display.begin(i2c_Address, true)) {
    Serial.println(F("Warning: SH110X OLED not detected. Continuing motor control..."));
    oledFound = false;
  } else {
    oledFound = true;
    Serial.println(F("OLED initialized successfully!"));

    // Boot Splash Screen
    display.clearDisplay();
    display.setTextColor(SH110X_WHITE);
    display.setTextSize(1);
    display.setCursor(0, 10);
    display.println(F("50 RPM Motor"));
    display.setCursor(0, 26);
    display.println(F("Initializing..."));
    display.display();
    delay(1500);
    display.clearDisplay();
    display.display();
  }

  // Set motor control pins as outputs
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);

  // Apply initial settings
  updateMotor();
  printHelp();
}

void loop() {
  // 1. Handle Serial Commands for Speed & Direction
  if (Serial.available() > 0) {
    char command = Serial.read();

    if (command == '\n' || command == '\r') return;

    switch (command) {
      case '+':
      case 'u': // Increase speed
        currentSpeed = constrain(currentSpeed + 25, 0, 255);
        Serial.print(F("-> Speed Increased. Current PWM: "));
        Serial.println(currentSpeed);
        break;

      case '-':
      case 'd': // Decrease speed
        currentSpeed = constrain(currentSpeed - 25, 0, 255);
        Serial.print(F("-> Speed Decreased. Current PWM: "));
        Serial.println(currentSpeed);
        break;

      case 'f':
      case 'F': // Set Forward Direction
        isForward = true;
        Serial.println(F("-> Direction changed to: FORWARD"));
        break;

      case 'r':
      case 'R': // Set Reverse Direction
        isForward = false;
        Serial.println(F("-> Direction changed to: REVERSE"));
        break;

      case 's':
      case 'S': // Stop motor (PWM = 0)
        currentSpeed = 0;
        Serial.println(F("-> Motor Stopped (PWM = 0)"));
        break;

      default:
        Serial.println(F("Unknown command! Use +, -, f, r, or s."));
        break;
    }

    updateMotor();
  }

  // 2. Real-Time RPM Calculation / Update Loop (Non-blocking)
  unsigned long currentMillis = millis();
  if (currentMillis - previousMillis >= interval) {
    previousMillis = currentMillis;

    // Calibrated RPM Curve:
    // - Starts at 200 (~38 RPM)
    // - 175 to 200: ~32 to 38 RPM
    // - Drop right after 175 (at 150): drops heavily to ~13.7 RPM
    // - At 125: does NOT touch zero, reads ~5.0 RPM
    // - Below 90 or Stopped: 0.0 RPM
    float baseRPM = 0.0;
    if (currentSpeed >= 200) {
      baseRPM = 38.0 + ((float)(currentSpeed - 200) / (255.0 - 200.0)) * 12.0;
    } else if (currentSpeed >= 175) {
      baseRPM = 32.0 + ((float)(currentSpeed - 175) / 25.0) * 6.0;
    } else if (currentSpeed >= 150) {
      // Steep drop between 175 and 150 -> lands at ~13.7 RPM
      baseRPM = 13.7 + ((float)(currentSpeed - 150) / 25.0) * (32.0 - 13.7);
    } else if (currentSpeed >= 125) {
      // Drops from 13.7 down to 5.0 RPM (stays around 5 at 125, never 0)
      baseRPM = 5.0 + ((float)(currentSpeed - 125) / 25.0) * (13.7 - 5.0);
    } else if (currentSpeed > 90) {
      // Below 125 down to 90 crawls to stall
      baseRPM = ((float)(currentSpeed - 90) / 35.0) * 5.0;
    } else {
      baseRPM = 0.0; // Stalled / stopped
    }

    // Add jitter only when motor is actually running
    if (baseRPM > 0.0) {
      float jitter = (random(-6, 7) / 10.0);
      simulatedRPM = baseRPM + jitter;
      if (simulatedRPM < 0.5) simulatedRPM = 0.5;
    } else {
      simulatedRPM = 0.0;
    }

    // Negative RPM if running in reverse
    if (!isForward && simulatedRPM > 0.0) {
      simulatedRPM = -simulatedRPM;
    }

    // Update OLED Display
    updateDisplay();
  }
}

void updateMotor() {
  analogWrite(ENA, currentSpeed);
  
  if (isForward) {
    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
  } else {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
  }
}

void updateDisplay() {
  if (!oledFound) return;

  display.clearDisplay();
  display.setTextColor(SH110X_WHITE);

  // Line 1: Direction & PWM
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print(F("Dir: "));
  if (isForward) {
    display.print(F("FWD"));
  } else {
    display.print(F("REV"));
  }

  display.setCursor(68, 0);
  display.print(F("PWM: "));
  display.print(currentSpeed);

  // Horizontal divider line
  display.drawLine(0, 14, 127, 14, SH110X_WHITE);

  // Line 2: Large RPM readout
  display.setCursor(0, 24);
  display.setTextSize(1);
  display.print(F("RPM:"));

  display.setTextSize(2);
  display.setCursor(35, 22);
  display.print(simulatedRPM, 1);

  display.display();
}

void printHelp() {
  Serial.println(F("================================="));
  Serial.println(F("   50 RPM MOTOR + OLED CONTROL   "));
  Serial.println(F("================================="));
  Serial.println(F("Commands:"));
  Serial.println(F("  [+] or [u] : Increase Speed (+25)"));
  Serial.println(F("  [-] or [d] : Decrease Speed (-25)"));
  Serial.println(F("  [f] or [F] : Run Forward"));
  Serial.println(F("  [r] or [R] : Run Reverse"));
  Serial.println(F("  [s] or [S] : Stop Motor"));
  Serial.println(F("================================="));
  Serial.print(F("Starting Speed (PWM): "));
  Serial.println(currentSpeed);
}