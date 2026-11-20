const int laserPin = 7;
const int ldrPin = A0;
const int lightThreshold = 140; // Calibrated midpoint

void setup() {
  pinMode(laserPin, OUTPUT);
  pinMode(ldrPin, INPUT);
  Serial.begin(9600);
  
  // Turn laser on permanently for alignment test
  digitalWrite(laserPin, HIGH);
  Serial.println("Laser ON. Align sensor and block/unblock beam to test.");
}

void loop() {
  int sensorValue = analogRead(ldrPin);
  
  Serial.print("LDR Value: ");
  Serial.print(sensorValue);
  
  // Remember: In your setup, Laser ON = LOW ADC value (< 140)
  if (sensorValue < lightThreshold) {
    Serial.println("  --> [LASER HIT DETECTED]");
  } else {
    Serial.println("  --> [BLOCKED / AMBIENT]");
  }
  
  delay(200);
}