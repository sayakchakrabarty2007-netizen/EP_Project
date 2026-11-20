const int sensorPin = 2; // Connect the sensor's signal (S) pin to Digital Pin 2

void setup() {
  Serial.begin(9600);
  pinMode(sensorPin, INPUT); // Set the pin as an input
  Serial.println("KY-010 Sensor Test Initialized...");
}

void loop() {
  int sensorState = digitalRead(sensorPin);

  // Print the current state to the Serial Monitor
  Serial.print("Sensor Value: ");
  Serial.print(sensorState);
  
  if (sensorState == HIGH) {
    Serial.println("  -> HIGH (Slot is Clear / Light passing)");
  } else {
    Serial.println("  -> LOW  (Slot is Blocked)");
  }

  delay(200); // Short delay to keep the Serial Monitor easy to read
}