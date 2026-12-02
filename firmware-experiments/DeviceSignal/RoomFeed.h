// Receive the existing PHW1 transmitter/receiver feeds on the station interface.
#pragma once
#include <WiFiUdp.h>
#include <mbedtls/md.h>



static const uint8_t nodes[2][6]={{0x30,0x76,0xf5,0x94,0x40,0xf8},{0xe0,0x8c,0xfe,0xe6,0x79,0xd0}};
static uint8_t authKey[32];


struct Link {
  uint32_t last=0,count=0;
  float previous[40]={},variation=0;
  bool continuous=false;
};
static Link links[3];

static bool parseKey(const String& value,uint8_t *out){
  if(value.length()!=64) return false;
  for(unsigned i=0;i<64;i++) if(!isxdigit((unsigned char)value[i])) return false;
  for(unsigned i=0;i<32;i++) out[i]=strtoul(value.substring(i*2,i*2+2).c_str(),nullptr,16);
  return true;
}

static void measure(Link &link,const uint8_t *iq){
  float shape[40],mean=0,delta=0;
  for(int i=0;i<40;i++){
    int k=i<20?i-25:i-14;
    int j=2*(64+(k+64)%64);
    shape[i]=20*log10f(fmaxf(1,hypotf((int8_t)iq[j],(int8_t)iq[j+1])));
    mean+=shape[i]/40;
  }
  bool continuous=link.count && millis()-link.last<300;
  for(int i=0;i<40;i++){
    float centered=shape[i]-mean;
    delta+=fabsf(centered-link.previous[i])/40;
    link.previous[i]=centered;
  }
  link.variation=continuous?.85f*link.variation+.15f*delta:0;
  link.continuous=continuous;link.last=millis();link.count++;
}

struct Sample { uint8_t edge; uint8_t iq[256]; uint32_t time; };
static QueueHandle_t samples;
static esp_err_t localStatus;
static void capture(void*,wifi_csi_info_t *info){
  static const uint8_t sender[]={0x1a,0,0,0,0,0};
  if(!info || !info->buf || info->len!=256 || info->rx_ctrl.sig_mode!=1 ||
     info->rx_ctrl.cwb || info->rx_ctrl.stbc || info->rx_ctrl.secondary_channel ||
     info->rx_ctrl.channel!=11)return;
  Sample sample;
  if(!memcmp(info->mac,sender,6))sample.edge=1;
  else if(!memcmp(info->mac,nodes[1],6))sample.edge=2;
  else return;
  memcpy(sample.iq,info->buf,256);sample.time=millis();
  xQueueSend(samples,&sample,0);
}
static esp_err_t startCapture(){
  samples=xQueueCreate(20,sizeof(Sample));
  if(!samples)return ESP_ERR_NO_MEM;
  wifi_csi_config_t cfg={};
  cfg.lltf_en=true;cfg.htltf_en=true;cfg.stbc_htltf2_en=true;cfg.ltf_merge_en=true;
  cfg.channel_filter_en=true;cfg.manu_scale=true;
  esp_err_t e=esp_wifi_set_promiscuous(true);
  if(e==ESP_OK)e=esp_wifi_set_csi_config(&cfg);
  if(e==ESP_OK)e=esp_wifi_set_csi_rx_cb(capture,nullptr);
  if(e==ESP_OK)e=esp_wifi_set_csi(true);
  return e;
}
static void pollLocal(){
  if(localStatus!=ESP_OK)return;
  Sample s;
  for(int i=0;i<20 && xQueueReceive(samples,&s,0)==pdTRUE;i++)
    if(millis()-s.time<300)measure(links[s.edge],s.iq);
}
