#include <Wire.h>
#include <MPU6050.h>

MPU6050 imu;

void setup() {
  Serial.begin(115200);
  Wire.begin();

  Serial.println("Initializing MPU-6050...");
  imu.initialize();

  // Test the I2C connection
  if (imu.testConnection()) {
    Serial.println("SUCCESS: MPU-6050 connected and ready!");
  } else {
    Serial.println("ERROR: MPU-6050 connection failed! Check your wiring (SDA, SCL, VCC, GND).");
  }
}

void loop() {
  int16_t ax, ay, az;
  int16_t gx, gy, gz;

  // Read raw 6-axis motion data (accelerometer + gyro)
  imu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);

  // Print values to the Serial Monitor
  Serial.print("Accel [X: ");
  Serial.print(ax);
  Serial.print(", Y: ");
  Serial.print(ay);
  Serial.print(", Z: ");
  Serial.print(az);
  Serial.print("] | Gyro [X: ");
  Serial.print(gx);
  Serial.print(", Y: ");
  Serial.print(gy);
  Serial.print(", Z: ");
  Serial.print(gz);
  Serial.println("]");

}