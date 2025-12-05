@echo off
REM KalpanaAGI Neural Engine Build Script
REM Clean architecture - Backpropagation only

call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"

if not exist build mkdir build

echo === Compiling Neural Core ===
cl /std:c++17 /EHsc /O2 /Iinclude /c src\matrix.cpp /Fobuild\matrix.obj
cl /std:c++17 /EHsc /O2 /Iinclude /c src\activation.cpp /Fobuild\activation.obj
cl /std:c++17 /EHsc /O2 /Iinclude /c src\dense_layer.cpp /Fobuild\dense_layer.obj
cl /std:c++17 /EHsc /O2 /Iinclude /c src\model.cpp /Fobuild\model.obj
cl /std:c++17 /EHsc /O2 /Iinclude /c src\embedding_layer.cpp /Fobuild\embedding_layer.obj
cl /std:c++17 /EHsc /O2 /Iinclude /c src\attention_layer.cpp /Fobuild\attention_layer.obj

echo === Compiling Utilities ===
cl /std:c++17 /EHsc /O2 /Iinclude /c src\tokenizer.cpp /Fobuild\tokenizer.obj

echo === Compiling Tasks ===
cl /std:c++17 /EHsc /O2 /Iinclude /c src\text_trainer.cpp /Fobuild\text_trainer.obj
cl /std:c++17 /EHsc /O2 /Iinclude /c src\logic_generator.cpp /Fobuild\logic_generator.obj

if %errorlevel% neq 0 exit /b %errorlevel%

echo === Compiling Tests ===
cl /std:c++17 /EHsc /O2 /Iinclude tests\test_matrix.cpp build\matrix.obj /Febuild\test_matrix.exe
cl /std:c++17 /EHsc /O2 /Iinclude tests\test_neural.cpp build\matrix.obj build\activation.obj build\dense_layer.obj build\model.obj /Febuild\test_neural.exe
cl /std:c++17 /EHsc /O2 /Iinclude tests\test_integration.cpp build\matrix.obj build\activation.obj build\dense_layer.obj build\model.obj build\embedding_layer.obj build\attention_layer.obj build\tokenizer.obj build\text_trainer.obj build\logic_generator.obj /Febuild\test_integration.exe

echo === Linking Main ===
cl /std:c++17 /EHsc /O2 /Iinclude src\main.cpp build\matrix.obj build\activation.obj build\dense_layer.obj build\model.obj build\embedding_layer.obj build\attention_layer.obj build\tokenizer.obj build\text_trainer.obj build\logic_generator.obj /Febuild\kalpana_v2.exe

if %errorlevel% neq 0 exit /b %errorlevel%

echo === Running Tests ===
build\test_matrix.exe
build\test_neural.exe
build\test_integration.exe

echo.
echo ==========================================
echo BUILD SUCCESSFUL! Run: build\kalpana_v2.exe
echo ==========================================
