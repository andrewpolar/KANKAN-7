#include <iostream>
#include <cmath>
#include <algorithm>
#include "Helper.h"
#include "Urysohn.h"

//Concept: Andrew Polar and Mike Poluektov
//Developer Andrew Polar

// License
// If the end user somehow manages to make billions of US dollars using this code,
// and happens to meet the developer begging for change outside a McDonald's,
// they are under no obligation to buy the developer a sandwich.

// Symmetry Clause
// Likewise, if the developer becomes rich and famous by publishing this code,
// and meets an unfortunate end user who went bankrupt using it,
// the developer is also under no obligation to buy the end user a sandwich.

//Publications:
//https://www.sciencedirect.com/science/article/abs/pii/S0016003220301149
//https://www.sciencedirect.com/science/article/abs/pii/S0952197620303742
//https://link.springer.com/article/10.1007/s10994-025-06800-6

//Website:
//http://OpenKAN.org

//This is demo and unit tests for sequential Newton-Kaczmarz method for Kolmogorov-Arnold networks.

//Compiles in Linux, here is the Makefile
//# Compiler and flags
//CXX = g++
//CXXFLAGS = -O2 - std = c++17 - Wall
//
//# Target name(final executable)
//TARGET = KANKAN-7
//
//# Source files
//SRCS = KANKAN-7.cpp
//
//# Object files
//OBJS = $(SRCS:.cpp = .o)
//
//# Default rule
//$(TARGET) : $(OBJS)
//$(CXX) $(CXXFLAGS) - o $@ $(OBJS)
//
//# Compile.cpp to.o
//% .o: % .cpp
//$(CXX) $(CXXFLAGS) - c $ < -o $@
//
//	# Clean rule
//	clean :
//rm - f $(OBJS) $(TARGET)

void Determinants44() {
	//configuration
	const int nInner = 70;
	const double alpha = 0.1;
	const int nTrainingRecords = 100'000;
	const int nValidationRecords = 20'000;
	const int nMatrixSize = 4;
	const int nFeatures = nMatrixSize * nMatrixSize;
	const double min = 0.0;
	const double max = 10.0;
	const double termination = 0.97;

	//generate datasets
	auto features_training = Helper::GenerateInput(nTrainingRecords, nFeatures, min, max);
	auto features_validation = Helper::GenerateInput(nValidationRecords, nFeatures, min, max);
	auto targets_training = Helper::ComputeDeterminantTarget(features_training, nMatrixSize);
	auto targets_validation = Helper::ComputeDeterminantTarget(features_validation, nMatrixSize);

	clock_t start_application = clock();
	clock_t current_time = clock();

	//find limits for targets
	double targetMin = *std::min_element(targets_training.begin(), targets_training.end());
	double targetMax = *std::max_element(targets_training.begin(), targets_training.end());

	// Instantiate models
	std::random_device rd;
	std::mt19937 rng(rd());
	std::vector<std::unique_ptr<UrysohnModel>> uInnerModels;
	for (int i = 0; i < nInner; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nFeatures, 3, min, max, targetMin, targetMax, rng);
		uInnerModels.push_back(std::move(model));
	}
	auto uOuterModel = std::make_unique<UrysohnModel>();
	InitializeUrysohnModel(*uOuterModel, nInner, 30, targetMin, targetMax, targetMin, targetMax, rng);

	//auxiliary buffers
	std::vector<double> models(nInner);
	std::vector<double> deltas(nInner);
	std::vector<double> derivatives(nInner);

	auto v = std::vector<double>(nValidationRecords);

	printf("Targets are determinants of random 4 * 4 matrices, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < 32; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass for inner level
			for (int i = 0; i < nInner; ++i) {
				models[i] = Compute(features_training[record], false, *uInnerModels[i]);
			}

			//steps: forward pass and back propagation for the outer level
			double prediction = Compute(models, false, *uOuterModel);
			ComputeDerivatives(derivatives, *uOuterModel);
			double residual = alpha * (targets_training[record] - prediction);
			for (int i = 0; i < nInner; ++i) {
				deltas[i] = derivatives[i] * residual;
			}
			Update(residual, *uOuterModel);

			//step: back propagation for inner level
			for (size_t i = 0; i < uInnerModels.size(); ++i) {
				Update(deltas[i], *uInnerModels[i]);
			}
		}

		//validation	
		for (int record = 0; record < nValidationRecords; ++record) {
			for (size_t i = 0; i < uInnerModels.size(); ++i) {
				models[i] = Compute(features_validation[record], true, *uInnerModels[i]);
			}
			v[record] = Compute(models, false, *uOuterModel);
		}
		double pearson = Helper::Pearson(v, targets_validation);

		//termination condition
		current_time = clock();
		printf("Epoch %d, pearson for validation %4.3f, Time %2.3f\n", epoch + 1, pearson, (double)(current_time - start_application) / CLOCKS_PER_SEC);
		if (pearson >= termination) break;
	}
	printf("\n");
}

void AreasOfTriangles() {
	//configuration
	const int nFeatures = 6;
	const int nTrainingRecords = 10'000;
	const int nValidationRecords = 2'000;
	const double min = 0.0;
	const double max = 1.0;
	auto features_training = Helper::MakeRandomMatrixForTriangles(nTrainingRecords, nFeatures, min, max);
	auto features_validation = Helper::MakeRandomMatrixForTriangles(nValidationRecords, nFeatures, min, max);
	auto targets_training = Helper::ComputeAreasOfTriangles(features_training);
	auto targets_validation = Helper::ComputeAreasOfTriangles(features_validation);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	//find limits for targets
	double targetMin = *std::min_element(targets_training.begin(), targets_training.end());
	double targetMax = *std::max_element(targets_training.begin(), targets_training.end());

	//configuration of network
	const int nU0 = 50;
	const int nU1 = 10;
	const int nU2 = 4;
	const int nPoints0 = 2;
	const int nPoints1 = 12;
	const int nPoints2 = 12;
	const int nPoints3 = 22;
	const double alpha = 0.005;
	const int nEpochs = 16;

	// Instantiate models
	std::random_device rd;
	std::mt19937 rng(rd());
	std::vector<std::unique_ptr<UrysohnModel>> layer0;
	for (int i = 0; i < nU0; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nFeatures, nPoints0, min, max, targetMin, targetMax, rng);
		layer0.push_back(std::move(model));
	}

	std::vector<std::unique_ptr<UrysohnModel>> layer1;
	for (int i = 0; i < nU1; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nU0, nPoints1, targetMin, targetMax, targetMin, targetMax, rng);
		layer1.push_back(std::move(model));
	}

	std::vector<std::unique_ptr<UrysohnModel>> layer2;
	for (int i = 0; i < nU2; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nU1, nPoints2, targetMin, targetMax, targetMin, targetMax, rng);
		layer2.push_back(std::move(model));
	}

	auto uOuterModel = std::make_unique<UrysohnModel>();
	InitializeUrysohnModel(*uOuterModel, nU2, nPoints3, targetMin, targetMax, targetMin, targetMax, rng);

	//auxiliary buffers
	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);
	std::vector<double> models2(nU2);

	std::vector<double> derivatives2(nU2);
	std::vector<std::vector<double>> derivatives1(nU2, std::vector<double>(nU1));
	std::vector<std::vector<double>> derivatives0(nU1, std::vector<double>(nU0));

	std::vector<double> deltas2(nU2);
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	auto v = std::vector<double>(nValidationRecords);

	printf("Targets are areas of random triangles, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass
			for (int i = 0; i < nU0; ++i) {
				models0[i] = Compute(features_training[record], false, *layer0[i]);
			}
			for (int i = 0; i < nU1; ++i) {
				models1[i] = Compute(models0, false, *layer1[i]);
			}
			for (int i = 0; i < nU2; ++i) {
				models2[i] = Compute(models1, false, *layer2[i]);
			}
			double prediction = Compute(models2, false, *uOuterModel);
			//end of forward pass

			//this is delta for outer layer
			double delta3 = alpha * (targets_training[record] - prediction);

			//this is delta for layer2
			ComputeDerivatives(derivatives2, *uOuterModel);					
			for (int i = 0; i < nU2; ++i) {
				deltas2[i] = derivatives2[i] * delta3;
			}

			//this is delta for layer1
			for (int i = 0; i < nU2; ++i) {
				ComputeDerivatives(derivatives1[i], *layer2[i]);
			}
			for (int j = 0; j < nU1; ++j) {
				deltas1[j] = 0.0;
				for (int i = 0; i < nU2; ++i) {
					deltas1[j] += derivatives1[i][j] * deltas2[i];
				}
			}

			//this is delta for layer0
			for (int i = 0; i < nU1; ++i) {
				ComputeDerivatives(derivatives0[i], *layer1[i]);
			}
			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives0[i][j] * deltas1[i];
				}
			}

			//step: update all layers
			Update(delta3, *uOuterModel);
			for (size_t i = 0; i < layer2.size(); ++i) {
				Update(deltas2[i], *layer2[i]);
			}
			for (size_t i = 0; i < layer1.size(); ++i) {
				Update(deltas1[i], *layer1[i]);
			}
			for (size_t i = 0; i < layer0.size(); ++i) {
				Update(deltas0[i], *layer0[i]);
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int i = 0; i < nU0; ++i) {
				models0[i] = Compute(features_validation[record], false, *layer0[i]);
			}
			for (int i = 0; i < nU1; ++i) {
				models1[i] = Compute(models0, false, *layer1[i]);
			}
			for (int i = 0; i < nU2; ++i) {
				models2[i] = Compute(models1, false, *layer2[i]);
			}
			v[record] = Compute(models2, false, *uOuterModel);
		}

		double pearson = Helper::Pearson(v, targets_validation);

		current_time = clock();
		printf("Epoch %d, Pearson: %f, time %2.3f\n", epoch, pearson,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);
	}
	printf("\n");
}

void Medians() {
	const int nTrainingRecords = 10'000;
	const int nValidationRecords = 2'000;
	const int nFeatures = 6;
	const int nTargets = 3;
	const double min = 0.0;
	const double max = 1.0;
	auto features_training = Helper::GenerateInputsMedians(nTrainingRecords, nFeatures, min, max);
	auto features_validation = Helper::GenerateInputsMedians(nValidationRecords, nFeatures, min, max);
	auto targets_training = Helper::ComputeTargetsMedians(features_training);
	auto targets_validation = Helper::ComputeTargetsMedians(features_validation);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	double targetMin = targets_training[0][0];
	double targetMax = targets_training[0][0];
	for (int i = 0; i < nTrainingRecords; ++i) {
		for (int j = 0; j < nTargets; ++j) {
			if (targets_training[i][j] < targetMin) targetMin = targets_training[i][j];
			if (targets_training[i][j] > targetMax) targetMax = targets_training[i][j];
		}
	}

	const int nU0 = 20;
	const int nU1 = 10;
	const int nU2 = 4;
	const int nU3 = nTargets;
	const int nPoints0 = 2;
	const int nPoints1 = 12;
	const int nPoints2 = 12;
	const int nPoints3 = 22;
	const double alpha = 0.005;
	const int nEpochs = 64;
	const double termination = 0.985;

	//Instantiate models
	std::random_device rd;
	std::mt19937 rng(rd());
	std::vector<std::unique_ptr<UrysohnModel>> layer0;
	for (int i = 0; i < nU0; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nFeatures, nPoints0, min, max, targetMin, targetMax, rng);
		layer0.push_back(std::move(model));
	}

	std::vector<std::unique_ptr<UrysohnModel>> layer1;
	for (int i = 0; i < nU1; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nU0, nPoints1, targetMin, targetMax, targetMin, targetMax, rng);
		layer1.push_back(std::move(model));
	}

	std::vector<std::unique_ptr<UrysohnModel>> layer2;
	for (int i = 0; i < nU2; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nU1, nPoints2, targetMin, targetMax, targetMin, targetMax, rng);
		layer2.push_back(std::move(model));
	}

	std::vector<std::unique_ptr<UrysohnModel>> layer3;
	for (int i = 0; i < nU3; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nU2, nPoints3, targetMin, targetMax, targetMin, targetMax, rng);
		layer3.push_back(std::move(model));
	}

	//auxiliary buffers
	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);
	std::vector<double> models2(nU2);
	std::vector<double> models3(nU3);

	std::vector<std::vector<double>> derivatives2(nU3, std::vector<double>(nU2));
	std::vector<std::vector<double>> derivatives1(nU2, std::vector<double>(nU1));
	std::vector<std::vector<double>> derivatives0(nU1, std::vector<double>(nU0));

	std::vector<double> deltas3(nU3);
	std::vector<double> deltas2(nU2);
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	auto actual0 = std::vector<double>(nValidationRecords);
	auto actual1 = std::vector<double>(nValidationRecords);
	auto actual2 = std::vector<double>(nValidationRecords);

	auto computed0 = std::vector<double>(nValidationRecords);
	auto computed1 = std::vector<double>(nValidationRecords);
	auto computed2 = std::vector<double>(nValidationRecords);

	printf("Targets are medians of random triangles, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass
			for (int i = 0; i < nU0; ++i) {
				models0[i] = Compute(features_training[record], false, *layer0[i]);
			}
			for (int i = 0; i < nU1; ++i) {
				models1[i] = Compute(models0, false, *layer1[i]);
			}
			for (int i = 0; i < nU2; ++i) {
				models2[i] = Compute(models1, false, *layer2[i]);
			}
			for (int i = 0; i < nU3; ++i) {
				models3[i] = Compute(models2, false, *layer3[i]);
			}
			//end of forward pass

			for (int j = 0; j < nU3; ++j) {
				deltas3[j] = (targets_training[record][j] - models3[j]) * alpha;
			}

			//this is delta for layer2
			for (int i = 0; i < nU3; ++i) {
				ComputeDerivatives(derivatives2[i], *layer3[i]);
			}
			for (int j = 0; j < nU2; ++j) {
				deltas2[j] = 0.0;
				for (int i = 0; i < nU3; ++i) {
					deltas2[j] += derivatives2[i][j] * deltas3[i];
				}
			}

			//this is delta for layer1
			for (int i = 0; i < nU2; ++i) {
				ComputeDerivatives(derivatives1[i], *layer2[i]);
			}
			for (int j = 0; j < nU1; ++j) {
				deltas1[j] = 0.0;
				for (int i = 0; i < nU2; ++i) {
					deltas1[j] += derivatives1[i][j] * deltas2[i];
				}
			}

			//this is delta for layer0
			for (int i = 0; i < nU1; ++i) {
				ComputeDerivatives(derivatives0[i], *layer1[i]);
			}
			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives0[i][j] * deltas1[i];
				}
			}

			//step: update all layers
			for (size_t i = 0; i < layer3.size(); ++i) {
				Update(deltas3[i], *layer3[i]);
			}
			for (size_t i = 0; i < layer2.size(); ++i) {
				Update(deltas2[i], *layer2[i]);
			}
			for (size_t i = 0; i < layer1.size(); ++i) {
				Update(deltas1[i], *layer1[i]);
			}
			for (size_t i = 0; i < layer0.size(); ++i) {
				Update(deltas0[i], *layer0[i]);
			}
		}

		for (int record = 0; record < nValidationRecords; ++record) {
			for (int i = 0; i < nU0; ++i) {
				models0[i] = Compute(features_validation[record], false, *layer0[i]);
			}
			for (int i = 0; i < nU1; ++i) {
				models1[i] = Compute(models0, false, *layer1[i]);
			}
			for (int i = 0; i < nU2; ++i) {
				models2[i] = Compute(models1, false, *layer2[i]);
			}
			for (int i = 0; i < nU3; ++i) {
				models3[i] = Compute(models2, false, *layer3[i]);
			}

			actual0[record] = targets_validation[record][0];
			actual1[record] = targets_validation[record][1];
			actual2[record] = targets_validation[record][2];

			computed0[record] = models3[0];
			computed1[record] = models3[1];
			computed2[record] = models3[2];
		}

		//pearsons for correlated targets
		double p1 = Helper::Pearson(computed0, actual0);
		double p2 = Helper::Pearson(computed1, actual1);
		double p3 = Helper::Pearson(computed2, actual2);

		current_time = clock();
		printf("Epoch %d, Pearsons for validation: %f, %f, %f, time %2.3f\n", epoch, p1, p2, p3,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);

		if (p1 > termination && p2 > termination && p3 > termination) break;
	}
	printf("\n");
}

void Tetrahedrons() {
	const int nTrainingRecords = 500'000;
	const int nValidationRecords = 50'000;
	const int nFeatures = 12;
	const int nTargets = 4;
	const double min = 0.0;
	const double max = 10.0;

	auto features_training = Helper::MakeRandomMatrix(nTrainingRecords, nFeatures, min, max);
	auto features_validation = Helper::MakeRandomMatrix(nValidationRecords, nFeatures, min, max);
	auto targets_training = Helper::ComputeTargetMatrix(features_training);
	auto targets_validation = Helper::ComputeTargetMatrix(features_validation);

	//data is ready, we start training
	clock_t start_application = clock();
	clock_t current_time = clock();

	double targetMin = targets_training[0][0];
	double targetMax = targets_training[0][0];
	for (int i = 0; i < nTrainingRecords; ++i) {
		for (int j = 0; j < nTargets; ++j) {
			if (targets_training[i][j] < targetMin) targetMin = targets_training[i][j];
			if (targets_training[i][j] > targetMax) targetMax = targets_training[i][j];
		}
	}

	const int nU0 = 60;
	const int nU1 = 10;
	const int nU2 = nTargets;
	const double alpha = 0.05;
	const int nPoints0 = 2;
	const int nPoints1 = 12;
	const int nPoints2 = 22;
	const int nEpochs = 64;
	const double termination = 0.975;

	//Instantiate models
	std::random_device rd;
	std::mt19937 rng(rd());
	std::vector<std::unique_ptr<UrysohnModel>> layer0;
	for (int i = 0; i < nU0; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nFeatures, nPoints0, min, max, targetMin, targetMax, rng);
		layer0.push_back(std::move(model));
	}

	std::vector<std::unique_ptr<UrysohnModel>> layer1;
	for (int i = 0; i < nU1; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nU0, nPoints1, targetMin, targetMax, targetMin, targetMax, rng);
		layer1.push_back(std::move(model));
	}

	std::vector<std::unique_ptr<UrysohnModel>> layer2;
	for (int i = 0; i < nU2; ++i) {
		auto model = std::make_unique<UrysohnModel>();
		InitializeUrysohnModel(*model, nU1, nPoints2, targetMin, targetMax, targetMin, targetMax, rng);
		layer2.push_back(std::move(model));
	}

	//auxiliary buffers
	std::vector<double> models0(nU0);
	std::vector<double> models1(nU1);
	std::vector<double> models2(nU2);

	std::vector<std::vector<double>> derivatives1(nU2, std::vector<double>(nU1));
	std::vector<std::vector<double>> derivatives0(nU1, std::vector<double>(nU0));

	std::vector<double> deltas2(nU2);
	std::vector<double> deltas1(nU1);
	std::vector<double> deltas0(nU0);

	auto actual0 = std::vector<double>(nValidationRecords);
	auto actual1 = std::vector<double>(nValidationRecords);
	auto actual2 = std::vector<double>(nValidationRecords);
	auto actual3 = std::vector<double>(nValidationRecords);

	auto computed0 = std::vector<double>(nValidationRecords);
	auto computed1 = std::vector<double>(nValidationRecords);
	auto computed2 = std::vector<double>(nValidationRecords);
	auto computed3 = std::vector<double>(nValidationRecords);

	printf("Targets are areas of faces of random tetrahedrons, %d\n", nTrainingRecords);
	for (int epoch = 0; epoch < nEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			//steps: forward pass
			for (int i = 0; i < nU0; ++i) {
				models0[i] = Compute(features_training[record], false, *layer0[i]);
			}
			for (int i = 0; i < nU1; ++i) {
				models1[i] = Compute(models0, false, *layer1[i]);
			}
			for (int i = 0; i < nU2; ++i) {
				models2[i] = Compute(models1, false, *layer2[i]);
			}
			//end of forward pass

			//delta for layer2
			for (int j = 0; j < nU2; ++j) {
				deltas2[j] = (targets_training[record][j] - models2[j]) * alpha;
			}

			//this is delta for layer1
			for (int i = 0; i < nU2; ++i) {
				ComputeDerivatives(derivatives1[i], *layer2[i]);
			}
			for (int j = 0; j < nU1; ++j) {
				deltas1[j] = 0.0;
				for (int i = 0; i < nU2; ++i) {
					deltas1[j] += derivatives1[i][j] * deltas2[i];
				}
			}

			//this is delta for layer0
			for (int i = 0; i < nU1; ++i) {
				ComputeDerivatives(derivatives0[i], *layer1[i]);
			}
			for (int j = 0; j < nU0; ++j) {
				deltas0[j] = 0.0;
				for (int i = 0; i < nU1; ++i) {
					deltas0[j] += derivatives0[i][j] * deltas1[i];
				}
			}

			//step: update all layers
			for (size_t i = 0; i < layer2.size(); ++i) {
				Update(deltas2[i], *layer2[i]);
			}
			for (size_t i = 0; i < layer1.size(); ++i) {
				Update(deltas1[i], *layer1[i]);
			}
			for (size_t i = 0; i < layer0.size(); ++i) {
				Update(deltas0[i], *layer0[i]);
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int i = 0; i < nU0; ++i) {
				models0[i] = Compute(features_validation[record], false, *layer0[i]);
			}
			for (int i = 0; i < nU1; ++i) {
				models1[i] = Compute(models0, false, *layer1[i]);
			}
			for (int i = 0; i < nU2; ++i) {
				models2[i] = Compute(models1, false, *layer2[i]);
			}

			actual0[record] = targets_validation[record][0];
			actual1[record] = targets_validation[record][1];
			actual2[record] = targets_validation[record][2];
			actual3[record] = targets_validation[record][3];

			computed0[record] = models2[0];
			computed1[record] = models2[1];
			computed2[record] = models2[2];
			computed3[record] = models2[3];
		}
		double p1 = Helper::Pearson(computed0, actual0);
		double p2 = Helper::Pearson(computed1, actual1);
		double p3 = Helper::Pearson(computed2, actual2);
		double p4 = Helper::Pearson(computed3, actual3);

		current_time = clock();
		printf("Epoch %d, Pearsons: %f %f %f %f, time %2.3f\n", epoch, p1, p2, p3, p4,
			(double)(current_time - start_application) / CLOCKS_PER_SEC);

		if (p1 > termination && p2 > termination && p3 > termination && p4 > termination) break;
	}
	printf("\n");
}

int main() {
	Determinants44();
	AreasOfTriangles();
	Medians();
	Tetrahedrons();
}

