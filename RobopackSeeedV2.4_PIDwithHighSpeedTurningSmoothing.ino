#include <Servo.h>

Servo LeftMotorPWM;
Servo RightMotorPWM;

#define LeftMotorLED D1
#define RightMotorLED D9

String cmd = "";
int LeftMotorPower = 90;
int RightMotorPower = 90;
int lastLP = LeftMotorPower;
int lastRP = RightMotorPower;

int maxAllowedPowerChange = 50;//needs testing

int TargetAngle = 0;
int DetectedAngle;

int TargetDistance = 2200;
int DetectedDistance;

bool NewCmd = false;

unsigned long lastValidSerialTime = 0;

// ============================================================================
// PID PARAMETERS - TUNE THESE FOR YOUR ROBOT
// ============================================================================

// Angle PID gains (Normal / Low Speed)
float angleKp = 1.25;    // Proportional gain for angle 1
float angleKi = 0.00;    // Integral gain for angle (start small!)
float angleKd = 0.25;    // Derivative gain for angle I THINK THIS SHOULD BE SMALLER, maybe .1 aswell?

// Angle PID gains (High Speed) - TUNE THESE
float highAngleKp = 0.4; // Usually lower at high speeds to prevent oscillation
float highAngleKi = 0.00;
float highAngleKd = 0.1; // Usually higher at high speeds to damp fast movements .4

// Speed thresholds for smooth PID transition
float transitionSpeedLow = 6.0;  // Speed where transition begins
float transitionSpeedHigh = 40.0; // Speed where transition ends (fully using high-speed constants)

// Distance PID gains
float distanceKp = 0.03; // Proportional gain for distance .003
float distanceKi = 0.000; // Integral gain for distance (start small!)
float distanceKd = 0.0015;   // Derivative gain for distance .0015
// f coefficient is in mid code :)

// PID state variables for ANGLE
float angleIntegral = 0.0;
float angleLastError = 0.0;
unsigned long angleLastTime = 0;

// PID state variables for DISTANCE
float distanceIntegral = 0.0;
float distanceLastError = 0.0;
unsigned long distanceLastTime = 0;

// Integral windup limits (prevents integral from growing too large)
float angleIntegralLimit = 500.0;
float distanceIntegralLimit = 1000.0;

// ============================================================================

void setup() {
  pinMode(LeftMotorLED, OUTPUT);
  pinMode(RightMotorLED, OUTPUT);

  LeftMotorPWM.attach(D10);
  RightMotorPWM.attach(D0);

  LeftMotorPWM.write(90);
  RightMotorPWM.write(90);

  Serial.begin(9600);
  
  // Initialize timing
  angleLastTime = millis();
  distanceLastTime = millis();
}

void loop() {
  readInput();
  setPower(LeftMotorPower, RightMotorPower);
}

void readInput() {
  if (!Serial.available()) {
    // Failsafe: If we haven't received a command in 1 second (1000ms), STOP.
    if (millis() - lastValidSerialTime > 200) {
      LeftMotorPower = 90;
      RightMotorPower = 90;
      resetPID();
    }
    return;
  }

  // Update our timeout timer since we have serial data
  lastValidSerialTime = millis();

  String line = Serial.readStringUntil('\n');
  cmd = line;

  if (cmd.indexOf('M') >= 0) ManualCommands();
  if (cmd.indexOf('A') >= 0) AutoCommands();

  if (NewCmd) {
    Serial.println("R" + String(RightMotorPower) + " L" + String(LeftMotorPower));
    NewCmd = false;
  }
}

void ManualCommands() {
  if (cmd.indexOf('M') >= 0) {
    NewCmd = true;
    int rIndex = cmd.indexOf('R');
    int lIndex = cmd.indexOf('L');

    RightMotorPower = cmd.substring(rIndex + 1).toInt();
    LeftMotorPower  = cmd.substring(lIndex + 1).toInt();

    LeftMotorPower = constrain(LeftMotorPower, 90 - 50, 90 + 50); // 50 range
    RightMotorPower = constrain(RightMotorPower, 90 - 50, 90 + 50);
    
    // Reset PID state when switching to manual
    resetPID();
  }
}

void AutoCommands() {
  if (cmd.indexOf('A') >= 0) {
    NewCmd = true;

    int tIndex = cmd.indexOf('T');
    int dIndex = cmd.indexOf('D');

    DetectedAngle = cmd.substring(tIndex + 1, dIndex).toInt();
    DetectedDistance = cmd.substring(dIndex + 1).toInt();

    // Calculate errors
    int angleError = DetectedAngle - TargetAngle;
    int distanceError = DetectedDistance - TargetDistance;

    //Deadzone Integration from me :)
    // if (abs(angleError) <= .5){
    //   angleError = 0;
    // }
    if (abs(distanceError) <= 200){
      distanceError = 0;
    }

    unsigned long currentTime = millis();
    float dt = (currentTime - angleLastTime) / 1000.0; // Shared time step
    
    if (dt > 0) {  // Avoid division by zero
      
      // ========================================================================
      // 1. DISTANCE PID CALCULATION
      // ========================================================================
      float distanceP = distanceError * distanceKp;
      
      distanceIntegral += distanceError * dt;
      distanceIntegral = constrain(distanceIntegral, -distanceIntegralLimit, distanceIntegralLimit);
      float distanceI = distanceIntegral * distanceKi;
      
      float distanceDerivative = (distanceError - distanceLastError) / dt;
      float distanceD = distanceDerivative * distanceKd;
      
      float speedCorrection = distanceP + distanceI + distanceD;

      // Add in the F coefficient 
      if (speedCorrection > 0){
        speedCorrection += 3;
      } else if (speedCorrection < 0){
        speedCorrection -= 3;
      }
      
      distanceLastError = distanceError;
      distanceLastTime = currentTime;
      
      // Constrain speed correction 
      speedCorrection = constrain(speedCorrection, -40, 40);

      // ========================================================================
      // 2. ANGLE PID CALCULATION (With Smooth Translation)
      // ========================================================================
      
      float currentSpeed = abs(speedCorrection);
      
      // Calculate interpolation factor 't' (0.0 at low speed, 1.0 at high speed)
      float t = (currentSpeed - transitionSpeedLow) / (transitionSpeedHigh - transitionSpeedLow);
      t = constrain(t, 0.0, 1.0); 

      // Linearly interpolate between the low and high speed PID constants
      float currentAngleKp = angleKp + t * (highAngleKp - angleKp);
      float currentAngleKi = angleKi + t * (highAngleKi - angleKi);
      float currentAngleKd = angleKd + t * (highAngleKd - angleKd);

      // Proportional
      float angleP = angleError * currentAngleKp;
      
      // Integral (accumulate error over time)
      angleIntegral += angleError * dt;
      angleIntegral = constrain(angleIntegral, -angleIntegralLimit, angleIntegralLimit);
      float angleI = angleIntegral * currentAngleKi;
      
      // Derivative (rate of change of error)
      float angleDerivative = (angleError - angleLastError) / dt;
      float angleD = angleDerivative * currentAngleKd;
      
      // Combined PID output for turning
      float turnCorrection = angleP + angleI + angleD;
      
      angleLastError = angleError;
      angleLastTime = currentTime;
      
      // Constrain turn correction
      turnCorrection = constrain(turnCorrection, -30, 30);

      // ========================================================================
      // 3. COMBINE CORRECTIONS AND APPLY TO MOTORS
      // ========================================================================
      
      // Base speed (90 = stop)
      int baseSpeed = 90;

      // Combine: speed moves both motors, turn adjusts differential
      LeftMotorPower = baseSpeed + speedCorrection + turnCorrection;
      RightMotorPower = baseSpeed + speedCorrection - turnCorrection;

      // Constrain final output
      LeftMotorPower = constrain(LeftMotorPower, (90 - 60), (90 + 60));
      RightMotorPower = constrain(RightMotorPower, (90 - 60), (90 + 60));
    }
  }
}

void resetPID() {
  // Reset all PID state variables
  angleIntegral = 0.0;
  angleLastError = 0.0;
  distanceIntegral = 0.0;
  distanceLastError = 0.0;
  angleLastTime = millis();
  distanceLastTime = millis();
}

void setPower(int LP, int RP){
  RP = 180 - RP;
  LP = constrain(LP, 0, 180);
  RP = constrain(RP, 0, 180);

  if (abs(LP - lastLP) > maxAllowedPowerChange){
    RP = 90;
    LP = 90;
  }
  if (abs(RP - lastRP) > maxAllowedPowerChange){
    RP = 90;
    LP = 90;
  }

  lastLP = LP;
  lastRP = RP;
  LeftMotorPWM.write(LP);
  RightMotorPWM.write(RP);

  if(LP != 90){
    digitalWrite(LeftMotorLED, HIGH);
  } else {
    digitalWrite(LeftMotorLED, LOW);
  }
  if(RP != 90){
    digitalWrite(RightMotorLED, HIGH);
  } else {
    digitalWrite(RightMotorLED, LOW);
  }
}