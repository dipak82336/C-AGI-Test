CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall -Iinclude

SRC_DIR = src
BUILD_DIR = build
TEST_DIR = tests

# Source files
SRCS = $(wildcard $(SRC_DIR)/*.cpp)
OBJS = $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))

# Test files
TEST_SRCS = $(wildcard $(TEST_DIR)/*.cpp)
TEST_EXES = $(patsubst $(TEST_DIR)/%.cpp, $(BUILD_DIR)/%, $(TEST_SRCS))

# Targets
all: $(OBJS) $(TEST_EXES)

# Compile source objects
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Compile tests
$(BUILD_DIR)/test_%: $(TEST_DIR)/test_%.cpp $(OBJS)
	$(CXX) $(CXXFLAGS) $< $(OBJS) -o $@

clean:
	rm -f $(BUILD_DIR)/*.o $(BUILD_DIR)/*.exe
