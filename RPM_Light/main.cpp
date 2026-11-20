// Motor Control Pins (e.g., via an L298N or similar motor driver)
const int ENA = 9;   // PWM Pin for speed control
const int IN1 = 8;   // Motor Direction Pin 1
const int IN2 = 7;   // Motor Direction Pin 2

// Photo Interrupter Pin
const int encoderPin = 2; // Pin 2 is an external interrupt pin (Interrupt 0) on Uno/Nano

// Encoder & RPM Variables
volatile unsigned long pulseCount = 0;  // Count pulses, modified inside ISR
unsigned long previousMillis = 0;       // Stores last time RPM was calculated
const long interval = 1000;             // Interval at which to calculate RPM (1 second)

const int slotsPerRevolution = 30;     // Total number of holes/slots on your disc[cite: 2]
float currentRPM = 0;

void setup() {
  // Initialize Serial Communication
  Serial.begin(9600);

  // Set motor control pins as outputs
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);

  // Set photo interrupter pin as input (using internal pullup if needed depending on module output)
  pinMode(encoderPin, INPUT_PULLUP);

  // Attach interrupt to the photo interrupter pin
  // FALLING or RISING depending on whether the signal goes LOW or HIGH when the beam is broken/unblocked.
  // RISING is typically used when the slot passes and the beam clears. Let's use RISING (adjust to FALLING if required).
  attachInterrupt(digitalPinToInterrupt(encoderPin), countPulse, RISING);

  // Set initial motor direction and speed
  setMotorDirection(true); // Set to true for forward, false for reverse
  setMotorSpeed(200);      // PWM speed value (0 - 255). (Note: User setpoint 200 reference applied!)
}

void loop() {
  unsigned long currentMillis = millis();

  // Every 1 second (1000 ms), calculate the RPM
  if (currentMillis - previousMillis >= interval) {
    previousMillis = currentMillis;

    // Disable interrupts temporarily while copying the volatile variable to prevent race conditions
    noInterrupts();
    unsigned long pulses = pulseCount;
    pulseCount = 0; // Reset pulse count for the next second
    interrupts();

    // Calculate RPM:
    // Pulses per second * 60 = Pulses per minute
    // Pulses per minute / slotsPerRevolution = Revolutions per minute (RPM)
    currentRPM = (pulses * 60.0) / slotsPerRevolution;

    // Print results to Serial Monitor
    Serial.print("Target PWM: 200 | Current RPM: ");
    Serial.println(currentRPM);
  }

  // Your main loop can handle other logic here without blocking motor or sensor performance
}

// Interrupt Service Routine (ISR) triggered on every pulse
void countPulse() {
  pulseCount++;
}

// Function to control motor speed via PWM
void setMotorSpeed(int speedValue) {
  analogWrite(ENA, constrain(speedValue, 0, 255));
}

// Function to control motor direction
void setMotorDirection(bool forward) {
  if (forward) {
    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
  } else {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
  }
}