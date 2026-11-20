#include <Arduino.h>
#include <Servo.h>

Servo panServo;
Servo tiltServo;

const int PAN_PIN = 9;
const int TILT_PIN = 10;
const int LASER_PIN = 12; // KY-008 'S' Signal Pin

// Current physical position vs Target position (in microseconds)
int currentPanUs = 1500;
int currentTiltUs = 1500;
int targetPanUs = 1500;
int targetTiltUs = 1500;

int shotRequested = 0;
int tempVal = 0;
char axis = 0;
int pendingPanUs = 1500;
int pendingTiltUs = 1500;

// Prevents servos from jerking to 1500 center on boot/connection.
// They only energize once Python sends the very first coordinate!
bool servosAttached = false;

// --- SMOOTH MOVEMENT TUNING ---
// Moves at most 5us every 4ms (~1250us/sec -> smooth, controlled, zero mechanical snapping)
// Lower STEP_US to 3 for even slower movement, or raise to 8 for faster sweeps.
const int STEP_US = 5;                  
const unsigned long SERVO_STEP_INTERVAL_MS = 4; 
unsigned long lastServoStepTime = 0;

// --- LASER TIMING TUNING ---
// 0 = IDLE/OFF, 1 = MOVING TO TARGET, 2 = SETTLING AT TARGET, 3 = LASER ON (VISIBLE HIT)
int laserState = 0;
unsigned long stateTimer = 0;
int settledPanUs = 1500;
int settledTiltUs = 1500;

const unsigned long SETTLE_PAUSE_MS = 120; // Pause after servo reaches coordinate before firing
const unsigned long LASER_ON_MS = 400;     // 400ms bright visible laser hit!

void setup() {
  Serial.begin(115200);
  
  pinMode(LASER_PIN, OUTPUT);
  digitalWrite(LASER_PIN, LOW); // Laser strictly OFF by default

  // Quick 80ms blink on boot just to confirm the laser wire is on Pin 12
  digitalWrite(LASER_PIN, HIGH);
  delay(80);
  digitalWrite(LASER_PIN, LOW);
}

void loop() {
  unsigned long now = millis();

  // 1. Read Target Coordinates: P<pan>T<tilt>S<0=move,1=pulse,2=cancel>\n
  while (Serial.available() > 0) {
    char c = Serial.read();
    
    if (c == 'P') {
      axis = 'P';
      tempVal = 0;
    } 
    else if (c == 'T') {
      if (axis == 'P') {
        pendingPanUs = constrain(tempVal, 600, 2400);
        axis = 'T';
      } else {
        axis = 0;
      }
      tempVal = 0;
    } 
    else if (c == 'S') {
      if (axis == 'T') {
        pendingTiltUs = constrain(tempVal, 600, 2400);
        axis = 'S';
      } else {
        axis = 0;
      }
      tempVal = 0;
    } 
    else if (c >= '0' && c <= '9') {
      if (axis != 0 && tempVal <= 2400) {
        tempVal = (tempVal * 10) + (c - '0');
      } else {
        axis = 0; // Reject oversized/incomplete packets instead of integer overflow.
      }
    } 
    else if (c == '\n') {
      if (axis == 'S') {
        shotRequested = tempVal;
      } else if (axis == 'T') {
        pendingTiltUs = constrain(tempVal, 600, 2400);
        shotRequested = 0;
      } else {
        axis = 0;
        continue;
      }
      if (shotRequested == 2) {
        digitalWrite(LASER_PIN, LOW);
        laserState = 0;
        axis = 0;
        continue; // Cancellation neither attaches servos nor changes their destination.
      }
      // Commit both axes together only after a complete line has arrived.
      targetPanUs = pendingPanUs;
      targetTiltUs = pendingTiltUs;

      // Attach servos on the very first valid command from Python so they never jump on startup
      if (!servosAttached) {
        currentPanUs = targetPanUs;
        currentTiltUs = targetTiltUs;
        panServo.attach(PAN_PIN, 500, 2500);
        tiltServo.attach(TILT_PIN, 500, 2500);
        panServo.writeMicroseconds(currentPanUs);
        tiltServo.writeMicroseconds(currentTiltUs);
        servosAttached = true;
      }
      
      // If Python requested a shot (S1), queue the laser state machine
      if (shotRequested == 1 && laserState == 0) {
        laserState = 1; // Wait until smooth servo glide finishes reaching target!
      }
      axis = 0;
    } else if (c != '\r') {
      axis = 0;
    }
  }

  // 2. Smooth Servo Interpolation (Eliminates violent snapping & holds last position)
  if (servosAttached && (now - lastServoStepTime >= SERVO_STEP_INTERVAL_MS)) {
    lastServoStepTime = now;

    // Smoothly step Pan toward targetPanUs
    if (currentPanUs < targetPanUs) {
      currentPanUs = min(currentPanUs + STEP_US, targetPanUs);
    } else if (currentPanUs > targetPanUs) {
      currentPanUs = max(currentPanUs - STEP_US, targetPanUs);
    }

    // Smoothly step Tilt toward targetTiltUs
    if (currentTiltUs < targetTiltUs) {
      currentTiltUs = min(currentTiltUs + STEP_US, targetTiltUs);
    } else if (currentTiltUs > targetTiltUs) {
      currentTiltUs = max(currentTiltUs - STEP_US, targetTiltUs);
    }

    panServo.writeMicroseconds(currentPanUs);
    tiltServo.writeMicroseconds(currentTiltUs);
  }

  // 3. Precision Laser Firing State Machine
  bool onTarget = (abs(currentPanUs - targetPanUs) <= STEP_US) && 
                  (abs(currentTiltUs - targetTiltUs) <= STEP_US);

  if (laserState == 1) {
    // Phase 1: Wait until servos have finished gliding to the exact target coordinate
    if (onTarget) {
      laserState = 2;
      stateTimer = now;
      settledPanUs = targetPanUs;
      settledTiltUs = targetTiltUs;
    }
  } 
  else if (laserState == 2) {
    // Phase 2: Pause 120ms so mechanical vibration stops completely, then fire laser
    if (!onTarget || targetPanUs != settledPanUs || targetTiltUs != settledTiltUs) {
      // A newly received coordinate invalidates the old settling interval.
      laserState = 1;
    } else if (now - stateTimer >= SETTLE_PAUSE_MS) {
      digitalWrite(LASER_PIN, HIGH); // LASER ON (Visible 400ms beam!)
      laserState = 3;
      stateTimer = now;
      Serial.print("FIRE ");
      Serial.print(currentPanUs);
      Serial.print(' ');
      Serial.println(currentTiltUs);
    }
  } 
  else if (laserState == 3) {
    // Phase 3: Keep laser visibly hitting the box for 400ms, then turn OFF
    if (now - stateTimer >= LASER_ON_MS || !onTarget ||
        targetPanUs != settledPanUs || targetTiltUs != settledTiltUs) {
      digitalWrite(LASER_PIN, LOW);
      laserState = 0;
    }
  }
}
