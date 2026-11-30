idf_component_register(SRCS "app_main.c" "radar_uart.c" "wifi_link.c" "telemetry.c" "sync.c"
                       INCLUDE_DIRS "."
                       REQUIRES nvs_flash esp_wifi esp_netif esp_event esp_timer driver mbedtls lwip heap)
if(PHANTOM_TX_FIXED_HZ)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PHANTOM_TX_FIXED_HZ=${PHANTOM_TX_FIXED_HZ})
endif()
