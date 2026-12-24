#include <iostream>
#include <iomanip>

class PidController {
public:
    PidController(double kp, double ki, double kd)
        : kp_(kp), ki_(ki), kd_(kd), integral_(0.0), prev_error_(0.0) {}

    double compute(double target, double measured, double dt) {
        double error = target - measured;

        integral_ += error * dt;
        double derivative = (dt > 0.0) ? (error - prev_error_) / dt : 0.0;
        prev_error_ = error;

        return kp_ * error + ki_ * integral_ + kd_ * derivative;
    }

private:
    double kp_;
    double ki_;
    double kd_;
    double integral_;
    double prev_error_;
};

int main() {
    PidController pid(2.0, 0.0, 0.0);

    double position = 0.0;
    const double target = 10.0;
    const double dt = 0.01;

    for (int step = 0; step < 200; ++step) {
        double output = pid.compute(target, position, dt);
        position += output * dt;

        if (step % 20 == 0) {
            std::cout << "step " << std::setw(3) << step
                      << "  position " << std::fixed << std::setprecision(4) << position
                      << "  error " << (target - position) << '\n';
        }
    }

    return 0;
}