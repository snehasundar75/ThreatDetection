// ================================================================
//  STM32 Threat Alert — Updated
//  Buzzer + LEDs stay ON as long as Pi holds PA0 HIGH
//  Buzzer turns OFF the moment Pi pulls PA0 LOW (yes confirmed)
//
//  Pin Map:
//  PB0  -> LED1
//  PC13 -> LED2 (active LOW — ON when LOW)
//  PB1  -> Buzzer
//  PA0  -> Input from Pi GPIO pin 18
// ================================================================

#define LED1      PB0
#define LED2      PC13
#define BUZZER    PB1
#define INPUT_PIN PA0

void setup() {
  pinMode(LED1,      OUTPUT);
  pinMode(LED2,      OUTPUT);
  pinMode(BUZZER,    OUTPUT);
  pinMode(INPUT_PIN, INPUT_PULLDOWN);

  // All off at start
  digitalWrite(LED1,   LOW);
  digitalWrite(LED2,   HIGH);  // PC13 active LOW — HIGH = OFF
  digitalWrite(BUZZER, LOW);
}

void loop() {

  if (digitalRead(INPUT_PIN) == HIGH) {
    // ── Pi says ALERT — buzz + blink until pin goes LOW ──
    digitalWrite(BUZZER, HIGH);

    // LED1 ON, LED2 ON (PC13 active LOW)
    digitalWrite(LED1, HIGH);
    digitalWrite(LED2, LOW);
    delay(200);

    // LED1 OFF, LED2 OFF
    digitalWrite(LED1, LOW);
    digitalWrite(LED2, HIGH);
    delay(200);

    // No fixed loop count — keeps running while INPUT_PIN HIGH
    // The moment Pi types 'yes' -> pin goes LOW -> drops into else

  } else {
    // ── Pi confirmed known person (yes) — everything OFF ──
    digitalWrite(BUZZER, LOW);
    digitalWrite(LED1,   LOW);
    digitalWrite(LED2,   HIGH);  // PC13 active LOW — HIGH = OFF
  }
}
