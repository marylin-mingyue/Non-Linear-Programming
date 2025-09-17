#include <bits/stdc++.h>
double compute_objective_function(double x[], int a, int n) {
    double function_value = 0.0;

    for (int i = 0; i < n / 2; i++) {
        double term1 = a * pow(x[i+1] - pow(x[i], 2), 2);
        double term2 = pow(1 - x[i], 2);
        function_value += term1 + term2;
    }

    return function_value;
}

double compute_odd_gradient(double xi, double xi_plus1, int a) {
    return (-4) * a * xi * (xi_plus1 - pow(xi, 2)) + 2 * (xi - 1);
}


double compute_even_gradient(double xi, double xi_plus1, int a) {
    return 2 * a * (xi_plus1 - pow(xi, 2));
}


double armijo_line_search(double x[], double direction[], double gradient[], int a, int n) {
    const double theta = 0.2;
    const double eta = 2.0;
    double step_size = 1.0;

    double initial_function_value = compute_objective_function(x, a, n);


    double directional_derivative = 0.0;
    for (int i = 0; i < n; i++) {
        directional_derivative += gradient[i] * direction[i];
    }


    double extended_step = step_size;
    double function_value_with_extended_step;

    do {
        extended_step *= eta;
        double temp_x[n];
        for (int i = 0; i < n; i++) {
            temp_x[i] = x[i] + extended_step * direction[i];
        }
        function_value_with_extended_step = compute_objective_function(temp_x, a, n);
    } while (function_value_with_extended_step <= initial_function_value +
             theta * extended_step * directional_derivative);

    // 回溯,如果不合适的话
    step_size = extended_step / eta;
    double function_value_with_step;

    do {
        step_size /= eta;
        double temp_x[n];
        for (int i = 0; i < n; i++) {
            temp_x[i] = x[i] + step_size * direction[i];
        }
        function_value_with_step = compute_objective_function(temp_x, a, n);
    } while (function_value_with_step > initial_function_value +
             theta * step_size * directional_derivative);

    printf("Directional derivative = %f, Step size = %f\n", directional_derivative, step_size);
    return step_size;
}

// 更新Hessian矩阵
void update_bfgs_matrix(double H_bfgs[][100], double s[], double y[], int n) {
    double s_dot_y = 0.0;
    for (int i = 0; i < n; i++) {
        s_dot_y += s[i] * y[i];
    }

    if (s_dot_y <= 0) {
        printf("Skipping BFGS update (curvature condition not satisfied)\n");
        return;
    }

    double rho = 1.0 / s_dot_y;

    double I_minus_rho_s_yT[100][100];
    double I_minus_rho_y_sT[100][100];
    double s_sT[100][100];

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            I_minus_rho_s_yT[i][j] = (i == j ? 1.0 : 0.0) - rho * s[i] * y[j];
            I_minus_rho_y_sT[i][j] = (i == j ? 1.0 : 0.0) - rho * y[i] * s[j];
            s_sT[i][j] = rho * s[i] * s[j];
        }
    }

    double temp_matrix[100][100];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            temp_matrix[i][j] = 0.0;
            for (int k = 0; k < n; k++) {
                temp_matrix[i][j] += I_minus_rho_s_yT[i][k] * H_bfgs[k][j];
            }
        }
    }

    double first_term[100][100];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            first_term[i][j] = 0.0;
            for (int k = 0; k < n; k++) {
                first_term[i][j] += temp_matrix[i][k] * I_minus_rho_y_sT[k][j];
            }
        }
    }


    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            H_bfgs[i][j] = first_term[i][j] + s_sT[i][j];
        }
    }

    printf("BFGS matrix updated successfully\n");
}

int main() {
    int a, n;
    printf("BFGS Optimization for Extended Rosenbrock Function\n");


    printf("Enter parameter a: ");
    scanf("%d", &a);
    printf("Enter dimension n (must be even): ");
    scanf("%d", &n);

    if (n % 2 != 0) {
        printf("Error: Dimension n must be even.\n");
        return 1;
    }


    double x[100], x_previous[100];
    double gradient[100], previous_gradient[100];
    double direction[100];
    double H_bfgs[100][100];


    for (int i = 0; i < n; i++) {
        x[i] = -1.0;
        x_previous[i] = x[i];
    }


    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            H_bfgs[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }


    double function_value = compute_objective_function(x, a, n);
    for (int i = 0; i < n; i += 2) {
        gradient[i] = compute_odd_gradient(x[i], x[i+1], a);
    }
    for (int i = 1; i < n; i += 2) {
        gradient[i] = compute_even_gradient(x[i-1], x[i], a);
    }


    double gradient_norm = 0.0;
    for (int i = 0; i < n; i++) {
        gradient_norm += gradient[i] * gradient[i];
    }
    gradient_norm = sqrt(gradient_norm);

    const double tolerance = 1e-5;
    int iteration = 0;

    // check point
    const int max_iterations = 1000;

    printf("\nStarting optimization process...\n");
    printf("Initial function value: %f\n", function_value);
    printf("Initial gradient norm: %f\n\n", gradient_norm);

    while (gradient_norm > tolerance && iteration < max_iterations) {
        iteration++;


        for (int i = 0; i < n; i++) {
            direction[i] = 0.0;
            for (int j = 0; j < n; j++) {
                direction[i] -= H_bfgs[i][j] * gradient[j];
            }
        }

        double direction_norm = 0.0;
        for (int i = 0; i < n; i++) {
            direction_norm += direction[i] * direction[i];
        }
        direction_norm = sqrt(direction_norm);

        for (int i = 0; i < n; i++) {
            direction[i] /= direction_norm;
        }

        double step_size = armijo_line_search(x, direction, gradient, a, n);

        for (int i = 0; i < n; i++) {
            x_previous[i] = x[i];
            x[i] += step_size * direction[i];
        }

        for (int i = 0; i < n; i++) {
            previous_gradient[i] = gradient[i];
        }

        for (int i = 0; i < n; i += 2) {
            gradient[i] = compute_odd_gradient(x[i], x[i+1], a);
        }
        for (int i = 1; i < n; i += 2) {
            gradient[i] = compute_even_gradient(x[i-1], x[i], a);
        }

        double s[100], y[100];
        for (int i = 0; i < n; i++) {
            s[i] = x[i] - x_previous[i];
            y[i] = gradient[i] - previous_gradient[i];
        }

        update_bfgs_matrix(H_bfgs, s, y, n);

        gradient_norm = 0.0;
        for (int i = 0; i < n; i++) {
            gradient_norm += gradient[i] * gradient[i];
        }
        gradient_norm = sqrt(gradient_norm);

        function_value = compute_objective_function(x, a, n);

        printf("Iteration %d: Function value = %f, Gradient norm = %f\n",
               iteration, function_value, gradient_norm);
    }

    printf("\nOptimization completed after %d iterations\n", iteration);
    printf("Final function value: %f\n", function_value);
    printf("Optimal solution:\n");

    for (int i = 0; i < n; i++) {
        printf("x[%d] = %f\n", i, x[i]);
    }

    return 0;
}
