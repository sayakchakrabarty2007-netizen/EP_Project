#include <Arduino.h>
const int enA = 3;
const int in1 = 9;
const int in2 = 8;

const int enB = 6;
const int in3 = 7;
const int in4 = 4;

void setup() {
  // 1. DISABLE ARDUINO'S BACKGROUND TIMEKEEPING TO PREVENT JITTER
  TIMSK0 = 0; 
  
  pinMode(enA, OUTPUT); pinMode(in1, OUTPUT); pinMode(in2, OUTPUT);
  pinMode(enB, OUTPUT); pinMode(in3, OUTPUT); pinMode(in4, OUTPUT);

  digitalWrite(enA, HIGH);
  digitalWrite(enB, HIGH);

  // 2. Configure Timer 1 for precise 40 kHz generation
  noInterrupts();
  TCCR1A = 0; 
  TCCR1B = 0; 
  TCNT1 = 0;
  
  TCCR1B |= (1 << WGM12);  // CTC mode
  TCCR1B |= (1 << CS10);   // No prescaler
  OCR1A = 199;             // Exactly 40,000 Hz
  TIMSK1 |= (1 << OCIE1A); // Enable interrupt
  interrupts();
}

ISR(TIMER1_COMPA_vect) {
  static bool state = false;
  state = !state;
  
  if (state) {
    // Both transducers push
    PORTB |= (1 << PB1);   PORTB &= ~(1 << PB0);
    PORTD |= (1 << PD7);   PORTD &= ~(1 << PD4); 
  } else {
    // Both transducers pull
    PORTB &= ~(1 << PB1);  PORTB |= (1 << PB0);
    PORTD &= ~(1 << PD7);  PORTD |= (1 << PD4);
  }
}

void loop() {
  // Empty. CPU is now 100% locked to the 40kHz hardware timer.
}