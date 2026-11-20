const int laserPin = 7;           // Digital pin driving the laser module
const int ldrPin = A0;            // Analog pin reading LDR intensity
const int lightThreshold = 185;   // Calibrated midpoint threshold
const int bitDelay = 150;         // Bit duration for LDR settling

void setup() {
  pinMode(laserPin, OUTPUT);
  pinMode(ldrPin, INPUT);
  Serial.begin(9600);
  
  digitalWrite(laserPin, LOW);
  delay(1000);
  Serial.println("--- Optical Laser Transceiver Ready ---");
  Serial.println("Type any message in the Serial Monitor and press Enter to transmit.");
}

// Transmit and simultaneously read back a single byte
bool transmitAndReceiveByte(char sentChar, char &receivedChar) {
  receivedChar = 0;
  
  // 1. Send Start Bit (Laser ON)
  digitalWrite(laserPin, HIGH);
  delay(bitDelay);
  
  // 2. Send 8 Data Bits (LSB first) and sample LDR
  for (int i = 0; i < 8; i++) {
    bool bitToSend = (sentChar >> i) & 0x01;
    
    if (bitToSend) {
      digitalWrite(laserPin, HIGH);
    } else {
      digitalWrite(laserPin, LOW);
    }
    
    delay(bitDelay - 20); 
    int sensorValue = analogRead(ldrPin);
    delay(20); 

    if (bitToSend && (sensorValue < lightThreshold)) {
      receivedChar |= (1 << i); 
    } else if (!bitToSend && (sensorValue >= lightThreshold)) {
      // Successfully received 0
    }
  }
  
  // 3. Send Stop Bit (Laser OFF)
  digitalWrite(laserPin, LOW);
  delay(bitDelay);

  return (sentChar == receivedChar);
}

// Function to broadcast an entire string over the laser link
void sendString(String message) {
  int totalChars = message.length();
  int successfulPackets = 0;

  Serial.println("\n-----------------------------------------");
  Serial.print("Transmitting Message: \"");
  Serial.print(message);
  Serial.println("\"");
  Serial.println("-----------------------------------------");

  for (int i = 0; i < totalChars; i++) {
    char sentChar = message.charAt(i);
    char recvChar = '\0';
    
    Serial.print("-> Sending [");
    Serial.print(i + 1);
    Serial.print("/");
    Serial.print(totalChars);
    Serial.print("]: '");
    Serial.print(sentChar);
    Serial.print("' ... ");

    bool success = transmitAndReceiveByte(sentChar, recvChar);

    if (success && (sentChar == recvChar)) {
      Serial.print("SUCCESS (Received '");
      Serial.print(recvChar);
      Serial.println("') [100% Match]");
      successfulPackets++;
    } else {
      Serial.print("CORRUPTED/LOST (Got '");
      Serial.print(recvChar);
      Serial.println("')");
    }
    
    delay(200); // Short pause between individual characters
  }

  Serial.println("-----------------------------------------");
  Serial.print("Transmission Complete. Accuracy: ");
  Serial.print((float)successfulPackets / totalChars * 100.0);
  Serial.println("%\n");
}

void loop() {
  // Check if user entered a custom message in the Serial Monitor
  if (Serial.available() > 0) {
    String inputMessage = Serial.readStringUntil('\n');
    inputMessage.trim(); // Remove newline or carriage return characters
    
    if (inputMessage.length() > 0) {
      sendString(inputMessage);
    }
  }
}