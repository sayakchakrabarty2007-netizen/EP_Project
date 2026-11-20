#include <Servo.h>

Servo shakerServo;

const int SERVO_PIN = 10; 

void setup() {
  shakerServo.attach(SERVO_PIN);
  
  // Start at center (90 degrees) for 2 seconds so you can align the horn
  shakerServo.write(90);
  delay(2000);
}

void loop() {
  // Rapid, tight oscillation around 90 degrees to produce linear vibration
  shakerServo.write(102);
  delay(35); // 35ms gives the SG90 just enough time to physically move
  
  shakerServo.write(78);
  delay(35);
}