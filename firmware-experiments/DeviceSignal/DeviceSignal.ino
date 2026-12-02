// Board 3 is a CSI observer and a station on the transmitter's existing network.
#include <WiFi.h>
#include <Preferences.h>
#include <esp_wifi.h>
#include <esp_timer.h>
#include "RoomFeed.h"

static WiFiUDP udp;
static uint8_t stationMac[6];
static uint32_t sequence;
static String input;

void setup(){
  Serial.begin(115200);
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.macAddress(stationMac);
  Preferences prefs;
  prefs.begin("device-signal",false);
  String password=prefs.getString("uplink","");
  String key=prefs.getString("team-key","");
  prefs.end();
  localStatus=startCapture();
  if(password.length() && parseKey(key,authKey)) WiFi.begin("PHANTOM-LOCAL",password.c_str());
}

static void command(){
  if(input=="STATUS"){
    Serial.printf("PHANTOM3 %s CSI=%d\n",WiFi.status()==WL_CONNECTED?"JOINED":"WAITING",int(localStatus));
  }else if(input.startsWith("SET ")){
    String key=input.substring(4,68), pass=input.substring(69);
    if(input.charAt(68)!=' ' || !parseKey(key,authKey) || pass.length()<8 || pass.length()>63){
      Serial.println("INVALID");return;
    }
    Preferences prefs;
    if(!prefs.begin("device-signal",false) || !prefs.putString("uplink",pass) || !prefs.putString("team-key",key)){
      Serial.println("SAVE_FAILED");return;
    }
    prefs.end();
    Serial.println("SAVED");
    Serial.flush();ESP.restart();
  }
}

static void report(){
  uint8_t buf[200]={};
  memcpy(buf,"PHW1",4);buf[4]=1;memcpy(buf+5,stationMac,6);
  memcpy(buf+11,&sequence,4);sequence++;
  int64_t now=esp_timer_get_time();memcpy(buf+15,&now,8);buf[23]=1;
  float values[2];
  for(int i=0;i<2;i++){
    const Link &l=links[i+1];
    values[i]=l.continuous && millis()-l.last<1500?l.variation:-1;
  }
  int n=snprintf((char*)buf+24,140,"PHANTOM_LINKS_V1,%d,%lu,%.3f,%lu,%.3f",int(localStatus),
    (unsigned long)links[1].count,values[0],(unsigned long)links[2].count,values[1])+24;
  uint8_t tag[32];
  if(mbedtls_md_hmac(mbedtls_md_info_from_type(MBEDTLS_MD_SHA256),authKey,32,buf,n,tag))return;
  memcpy(buf+n,tag,12);
  if(udp.beginPacket(IPAddress(192,168,4,10),8792)){
    udp.write(buf,n+12);udp.endPacket();
  }
}

void loop(){
  while(Serial.available()){
    char c=Serial.read();
    if(c=='\n'){command();input="";}
    else if(c!='\r' && input.length()<160)input+=c;
  }
  pollLocal();
  static uint32_t lastSend;
  if(WiFi.status()==WL_CONNECTED && millis()-lastSend>=500){lastSend=millis();report();}
  delay(1);
}
