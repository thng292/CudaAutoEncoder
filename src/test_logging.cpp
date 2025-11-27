#include <thread>
#include <vector>

#include "logging.hpp"

// -------------------------------------------------------------------------
// Usage Example
// -------------------------------------------------------------------------

void worker_thread(int id)
{
    LogInfo("Worker thread {} started processing", id);
    std::this_thread::sleep_for(std::chrono::milliseconds(100 * id));
    if (id % 2 == 0) {
        LogWarn("Worker {} encountered a minor hiccup", id);
    }
    LogInfo("Worker thread {} finished", id);
}

int main()
{
    // 1. Initialize Logger
    Logger::Init("app_debug.log", true);
    Logger::SetLogLevel(LogLevel::DEBUG);

    LogInfo("Application Starting...");

    // 2. Test Variable Arguments (std::format style)
    int user_id = 42;
    std::string username = "admin";
    double uptime = 123.456;

    LogDebug("User login attempt: ID={}, Username={}", user_id, username);
    LogInfo("System uptime: {:.2f} seconds", uptime);

    // 3. Test Levels
    LogWarn("Disk space is running low: {}% remaining", 15);
    LogError("Failed to connect to database at {}", "127.0.0.1:5432");
    LogCritical("System Core Meltdown Imminent!");

    // 4. Test Thread Safety
    LogInfo("Starting thread pool test...");
    std::vector<std::thread> threads;
    for (int i = 1; i <= 5; ++i) {
        threads.emplace_back(worker_thread, i);
    }

    for (auto& t : threads) {
        t.join();
    }

    LogInfo("Application Closing cleanly.");

    return 0;
}
