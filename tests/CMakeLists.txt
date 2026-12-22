find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE openmp_worker)
add_test(NAME core COMMAND test_core)

add_executable(test_exchange test_exchange.cpp)
target_link_libraries(test_exchange PRIVATE exchange)
foreach(ranks 1 4)
  add_test(NAME exchange_${ranks}
    COMMAND ${MPIEXEC_EXECUTABLE} --bind-to none --oversubscribe
            ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:test_exchange>)
endforeach()
# A mistake in these can make a program wait for ever.
set_tests_properties(core exchange_1 exchange_4 PROPERTIES TIMEOUT 120)

add_executable(make_frames make_frames.cpp)
target_link_libraries(make_frames PRIVATE detection)

add_test(NAME stops_cleanly
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/stops_cleanly.sh ${PROJECT_BINARY_DIR}
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(stops_cleanly PROPERTIES TIMEOUT 120)

# These two need the model. They exit with 77 without it, which CTest shows as skipped.
add_test(NAME known_objects
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/known_objects.py
          ${PROJECT_BINARY_DIR}
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
add_test(NAME same_detections
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/compare_versions.sh ${PROJECT_BINARY_DIR}
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(known_objects same_detections PROPERTIES SKIP_RETURN_CODE 77)

add_test(NAME readme_numbers
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/test_readme.py)
