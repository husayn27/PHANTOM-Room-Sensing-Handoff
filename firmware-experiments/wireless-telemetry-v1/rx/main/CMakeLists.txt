idf_component_register(SRC_DIRS "."
                       INCLUDE_DIRS "."
                       REQUIRES nvs_flash esp_wifi esp_netif esp_event esp_timer driver esp_adc mbedtls lwip heap espressif__esp_csi_gain_ctrl)
if(PHANTOM_CSI_B64)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PHANTOM_CSI_B64=1)
endif()
