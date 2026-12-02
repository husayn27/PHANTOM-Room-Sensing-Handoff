// Third-board USB observer for the original PHANTOM channel-11 transmitter.
#include <WiFi.h>
#include <esp_wifi.h>
#include <esp_rom_crc.h>
#include <mbedtls/base64.h>

struct Frame { uint32_t us; int rssi, rate, mcs, noise; bool invalid; uint8_t iq[256]; };
static QueueHandle_t frames;
static volatile uint32_t matched, compatible, dropped;
static esp_err_t status;
static void capture(void*,wifi_csi_info_t *p){
  static const uint8_t sender[]={0x1a,0,0,0,0,0};
  if(!p || !p->buf || memcmp(p->mac,sender,6)) return;
  matched++;
  if(p->len!=256 || p->rx_ctrl.sig_mode!=1 || p->rx_ctrl.cwb ||
     p->rx_ctrl.stbc || p->rx_ctrl.secondary_channel || p->rx_ctrl.channel!=11)return;
  compatible++;
  Frame f;
  f.us=p->rx_ctrl.timestamp; f.rssi=p->rx_ctrl.rssi; f.invalid=p->first_word_invalid;
  f.rate=p->rx_ctrl.rate; f.mcs=p->rx_ctrl.mcs; f.noise=p->rx_ctrl.noise_floor;
  memcpy(f.iq,p->buf,256);
  if(xQueueSend(frames,&f,0)!=pdTRUE)dropped++;
}
void setup(){
  Serial.begin(921600);
  WiFi.persistent(false); WiFi.mode(WIFI_STA); WiFi.setAutoReconnect(false); WiFi.disconnect(false,false);
  WiFi.setSleep(false);
  frames=xQueueCreate(16,sizeof(Frame));
  status=frames?esp_wifi_set_channel(11,WIFI_SECOND_CHAN_NONE):ESP_ERR_NO_MEM;
  wifi_csi_config_t cfg={};
  cfg.lltf_en=cfg.htltf_en=cfg.stbc_htltf2_en=cfg.ltf_merge_en=cfg.channel_filter_en=cfg.manu_scale=true;
  if(status==ESP_OK)status=esp_wifi_set_promiscuous(true);
  if(status==ESP_OK)status=esp_wifi_set_csi_config(&cfg);
  if(status==ESP_OK)status=esp_wifi_set_csi_rx_cb(capture,nullptr);
  if(status==ESP_OK)status=esp_wifi_set_csi(true);
}
void loop(){
  static uint32_t last,seq;
  if(millis()-last>=1000){
    last=millis();Serial.printf("PHANTOM_USB3_V1,%d,%lu,%lu,%lu\n",int(status),(unsigned long)matched,(unsigned long)compatible,(unsigned long)dropped);
  }
  Frame f;
  if(!frames || xQueueReceive(frames,&f,1)!=pdTRUE)return;
  char header[128];uint8_t encoded[345];size_t len;
  int n=snprintf(header,sizeof(header),"CSI_B64,%lu,%d,%d,1,%d,0,0,%d,11,0,%lu,256,%d,",(unsigned long)seq++,f.rssi,f.rate,f.mcs,f.noise,(unsigned long)f.us,int(f.invalid));
  uint32_t crc=esp_rom_crc32_le(esp_rom_crc32_le(0,(uint8_t*)header,n),f.iq,256);
  if(!mbedtls_base64_encode(encoded,sizeof(encoded),&len,f.iq,256))Serial.printf("%s%08lx,%s\n",header,(unsigned long)crc,encoded);
}
