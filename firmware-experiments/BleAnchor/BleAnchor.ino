#include <BLEDevice.h>
#include <BLEScan.h>

static BLEUUID target("8e301701-b315-42bd-8017-8c2b54f47aa1");
static QueueHandle_t readings;

class TargetScanner : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice device) override {
    if (device.isAdvertisingService(target)) {
      int rssi = device.getRSSI();
      xQueueSend(readings, &rssi, 0);
    }
  }
};
static TargetScanner scanner;

void setup() {
  Serial.begin(115200);
  readings = xQueueCreate(32, sizeof(int));
  BLEDevice::init("");
  BLEScan *scan = BLEDevice::getScan();
  scan->setActiveScan(true);
  scan->setInterval(100);
  scan->setWindow(90);
  scan->setAdvertisedDeviceCallbacks(&scanner, true);
  scan->start(0, nullptr, false);
}

void loop() {
  static uint32_t heartbeat = 0;
  int rssi;
  if (xQueueReceive(readings, &rssi, pdMS_TO_TICKS(100))) {
    Serial.printf("PHANTOM_BLE_RSSI,%d\n", rssi);
  }
  if (millis() - heartbeat >= 1000) {
    heartbeat = millis();
    Serial.println("PHANTOM_BLE_READY");
  }
}
