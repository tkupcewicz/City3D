get_filename_component(PROJECT_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
project(City3D_CLI)

add_executable(City3D_CLI main.cpp)

set_target_properties(City3D_CLI PROPERTIES FOLDER "CLI examples")

target_link_libraries(City3D_CLI basic math model method)
