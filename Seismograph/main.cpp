#include <Wire.h>
#include <MPU6050.h>
#include <Servo.h>

MPU6050 imu;
Servo undergroundServo; // Pin 9: Weak warning (80° - 90°)
Servo upperServo;       // Pin 10: Strong shake (75° - 90°)

const int BUZZER_PIN = 8;
const int UNDERGROUND_PIN = 9;
const int UPPER_PIN = 3;

int16_t ax, ay, az;
int32_t baseX = 0, baseY = 0, baseZ = 0;

void setup() {
  Wire.begin();
  Wire.setClock(400000); // Fast I2C for smooth IMU reads
  Serial.begin(115200);

  pinMode(BUZZER_PIN, OUTPUT);

  imu.initialize();
  imu.setFullScaleAccelRange(MPU6050_ACCEL_FS_4);

  undergroundServo.attach(UNDERGROUND_PIN);
  upperServo.attach(UPPER_PIN);

  // Default both servos to center neutral (90 degrees)
  undergroundServo.write(90);
  upperServo.write(90);

  // Auto-zero calibration on startup
  delay(500);
  for (int i = 0; i < 50; i++) {
    imu.getAcceleration(&ax, &ay, &az);
    baseX += ax;
    baseY += ay;
    baseZ += az;
    delay(5);
  }
  baseX /= 50;
  baseY /= 50;
  baseZ /= 50;

  // Fixed graph scale header for Serial Plotter
  Serial.println("Upper_Limit:15000\tLower_Limit:-15000\tSeismic_X\tSeismic_Y\tSeismic_Z");
  delay(1000);
}

void loop() {
  // --- STEP 1: UNDERGROUND WARNING (80° - 90°) ---
  // Underground servo moves, buzzer is OFF. Graph remains flat.
  unsigned long startTime = millis();
  while (millis() - startTime < 1500) {
    undergroundServo.write(80);
    noTone(BUZZER_PIN); 
    plotIMU();
    delay(60);
    
    undergroundServo.write(90);
    noTone(BUZZER_PIN);
    plotIMU();
    delay(60);
  }
  undergroundServo.write(90); // Lock center

  // --- STEP 2: THE WARNING GAP / BEEPING ALARM INTERVAL (2 Seconds) ---
  // The buzzer pulses with a clear beeping pattern while the graph stays flat.
  startTime = millis();
  unsigned long lastBeepToggle = startTime;
  bool beepState = false;
  
  while (millis() - startTime < 5000) {
    // Toggle beep every 150 milliseconds
    if (millis() - lastBeepToggle >= 150) {
      lastBeepToggle = millis();
      beepState = !beepState;
      if (beepState) {
        tone(BUZZER_PIN, 1000); // Beep ON (1000 Hz tone)
      } else {
        noTone(BUZZER_PIN);     // Beep OFF
      }
    }
    plotIMU();
    delay(20);
  }
  noTone(BUZZER_PIN); // Ensure buzzer is off before the quake hits

  // --- STEP 3: UPPER SERVO STRONG SHAKE (75° - 90°) + IMU PLOTTING ---
  // The earthquake hits! Buzzer is OFF. Graph erupts into active waves.
  startTime = millis();
  while (millis() - startTime < 1500) {
    upperServo.write(60); // Safe strong shake angle
    plotIMU();
    delay(30);
    
    upperServo.write(90);
    plotIMU();
    delay(30);
  }
  upperServo.write(90); // Lock center

  // --- STEP 4: REST PERIOD BEFORE RESTARTING (2 Seconds) ---
  startTime = millis();
  while (millis() - startTime < 2000) {
    plotIMU();
    delay(50);
  }
}

// Helper function to keep the Serial Plotter streaming data cleanly
void plotIMU() {
  imu.getAcceleration(&ax, &ay, &az);
  Serial.print(15000);
  Serial.print("\t");
  Serial.print(-15000);
  Serial.print("\t");
  Serial.print(ax - baseX);
  Serial.print("\t");
  Serial.print(ay - baseY);
  Serial.println(az - baseZ);
}