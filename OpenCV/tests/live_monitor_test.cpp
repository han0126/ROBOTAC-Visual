#include "live_monitor.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace std::chrono_literals;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    live::Monitor monitor("monitor-test");
    live::Clock::time_point now{};
    monitor.push({}, 1, now);
    check(!monitor.recording() && !monitor.render().empty(), "Idle plot");
    monitor.start();
    const auto path = monitor.file();
    check(monitor.recording(), "Start CSV");

    live::Sample first{{3100, -50}, measurement::Output{{3000, -60}, false, 7}, {50, 0, 150, 90}, .35};
    live::Sample second{{2100, 120}, measurement::Output{{2000, 110}, false, 8}, {350, 0, 100, 60}, .4};
    monitor.push({{first, second}}, 2, now += 20ms);
    first.filtered->held = true;
    second.bounds.width = 200;
    second.bounds.height = 150;
    monitor.push({{second, first}}, 3, now += 43ms);
    check(!monitor.render().empty(), "Hold plot");
    monitor.push({}, 4, now += 30ms);
    monitor.push({{}, live::Gap::Rejected}, 5, now += 40ms);
    monitor.push({{}, live::Gap::SizeMismatch}, 6, now += 40ms);
    first.filtered.reset();
    monitor.push({{first}}, 7, now += 40ms);
    monitor.stop();
    check(!monitor.recording() && !monitor.writeFailed(), "Finish CSV");
    std::ifstream csv(path);
    std::string line;
    std::getline(csv, line);
    check(line.starts_with("elapsed_s,frame,board_index,track_id,plotted,status,"), "CSV header");
    const auto row = [&] {
        check(static_cast<bool>(std::getline(csv, line)), "Missing row");
        check(std::count(line.begin(), line.end(), ',') == 10, "CSV column count");
        return line;
    };
    check(row() == "0.000000,2,1,7,1,ok,3.100000,3.000000,-0.050000,-0.060000,0.350000", "Units and signs");
    check(row().starts_with("0.000000,2,2,8,0,ok,"), "Secondary board");
    check(row().starts_with("0.043000,3,1,8,0,ok,"), "Changed order");
    check(row().starts_with("0.043000,3,2,7,1,hold,"), "Retain track on hold");
    check(row().ends_with(",missing,,,,,"), "Missing data");
    check(row().ends_with(",pnp_rejected,,,,,"), "Rejected data");
    check(row().ends_with(",size_mismatch,,,,,"), "Size mismatch");
    check(row().ends_with(",raw_only,3.100000,,-0.050000,,0.350000"), "Raw only");
    check(!std::getline(csv, line), "Unexpected rows");
    monitor.start();
    check(monitor.file() != path && monitor.recording(), "New file per recording");
    monitor.push({{first}}, 8, now += 11s);
    monitor.stop();
    check(!monitor.render().empty(), "History expiration");
    live::Monitor invalid(path);
    invalid.start();
    check(!invalid.recording() && invalid.writeFailed(), "CSV error handling");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
