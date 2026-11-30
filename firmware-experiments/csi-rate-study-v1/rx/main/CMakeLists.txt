idf_component_register(SRC_DIRS "." INCLUDE_DIRS ".")
if(PHANTOM_CSI_B64)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PHANTOM_CSI_B64=1)
endif()
