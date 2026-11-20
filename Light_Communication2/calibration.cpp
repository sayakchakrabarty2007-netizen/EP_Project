const int laserPin = 7;   // Digital pin driving the laser module
const int ldrPin = A0;    // Analog pin reading LDR intensity

void setup() {
  pinMode(laserPin, OUTPUT);
  pinMode(ldrPin, INPUT);
  Serial.begin(9600);
  
  Serial.println("=== LDR Sensor Calibration Tool ===");
  Serial.println("Instructions:");
  Serial.println("1. Ensure the laser is aligned with the LDR.");
  Serial.println("2. Watch the Min (OFF) and Max (ON) values populate.");
  Serial.println("=====================================\n");
  
  // Start with laser OFF to measure ambient baseline
  digitalWrite(laserPin, LOW);
  delay(1000);
}

void loop() {
  // Test 1: Measure ambient light (Laser OFF)
  digitalWrite(laserPin, LOW);
  delay(500);
  int offReading = analogRead(ldrPin);

  // Test 2: Measure laser light (Laser ON)
  digitalWrite(laserPin, HIGH);
  delay(500);
  int onReading = analogRead(ldrPin);

  // Calculate midpoint threshold
  int recommendedThreshold = (onReading + offReading) / 2;

  // Print diagnostics to Serial Monitor
  Serial.print("Ambient (Laser OFF): ");
  Serial.print(offReading);
  Serial.print("\t|\t");
  Serial.print("Laser Active (Laser ON): ");
  Serial.print(onReading);
  Serial.print("\t|\t");
  Serial.print("**Recommended Threshold:** ");
  Serial.println(recommendedThreshold);

  delay(1000); // Repeat calibration loop every second
}