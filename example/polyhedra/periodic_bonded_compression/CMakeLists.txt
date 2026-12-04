message(STATUS "Example polyhedron::periodic_bonded_compression")
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/two_fragments.shp ${CMAKE_CURRENT_SOURCE_DIR}/bonded_spheres.txt
     ${CMAKE_CURRENT_SOURCE_DIR}/bonded_spheres_27.txt
     DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

# sequential run only: check_bonds.py reads the file written by this single run
set(TestName PolyhedraPeriodicBondedCompression)
add_test(NAME Example_ExaDEM_${TestName}
         COMMAND ${CMAKE_BINARY_DIR}/exaDEM ${CMAKE_CURRENT_SOURCE_DIR}/periodic_bonded_compression.msp
                 ${CMAKE_CURRENT_SOURCE_DIR}/regression_test_periodic_bonded_compression.msp --omp_num_threads 1
         WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# BrokenInterfaces.txt is appended to: the output directory is removed before the run
add_test(NAME Example_ExaDEM_${TestName}_Clean
         COMMAND ${CMAKE_COMMAND} -E rm -rf ${CMAKE_CURRENT_BINARY_DIR}/PeriodicBondedCompressionDir)
set_tests_properties(Example_ExaDEM_${TestName}_Clean PROPERTIES FIXTURES_SETUP ${TestName}_Clean)
set_tests_properties(Example_ExaDEM_${TestName} PROPERTIES FIXTURES_REQUIRED ${TestName}_Clean
                                                           FIXTURES_SETUP ${TestName})

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME Example_ExaDEM_${TestName}_Check
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_bonds.py --dir ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(Example_ExaDEM_${TestName}_Check PROPERTIES FIXTURES_REQUIRED ${TestName})
endif()
