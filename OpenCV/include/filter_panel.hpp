#pragma once

#include "measurement_filter.hpp"

namespace live {

// 右侧调参面板。鼠标事件只编辑临时值，主循环在两次采集之间应用和保存。
class FilterPanel {
public:
    static constexpr int width = 320;
    FilterPanel(const measurement::Settings& settings, std::filesystem::path path);

    void draw(cv::Mat& canvas);
    static void mouse(int event, int x, int y, int flags, void* userdata);
    void cancelDrag();
    bool apply(int key, measurement::LiveFilter& filter);

private:
    enum class State { Ready, Changed, Saved, Reverted, SaveFailed };
    enum class Action { None, Save, Revert };
    measurement::Settings current_, saved_;
    std::filesystem::path path_;
    int dragging_ = -1;
    Action pressed_ = Action::None, requested_ = Action::None;
    State state_ = State::Ready;
    cv::Mat cached_;
    bool redraw_ = true;

    void onMouse(int event, int x, int y, int flags);
};

} // namespace live
