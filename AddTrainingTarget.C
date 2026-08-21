#include "ROOT/RDataFrame.hxx"
#include "TFile.h"
#include "TTree.h"
#include "TString.h"
#include "TChain.h"
#include "TLorentzVector.h"
#include "TLegend.h"
#include <iostream>
#include <atomic>
#include <mutex>
#include <thread>
#include <fstream>


using namespace ROOT; 


std::once_flag flag; 


 

void AddTrainingTarget(const TString& filename, bool isData = false) 
{
	ROOT::EnableImplicitMT(); 

	std::cout << "Starting processing" << std::endl; 


	TChain* chain = new TChain("Events"); //auto chain = std::make_unique<TChain>("Events"); 


	TString outname = filename; 
	outname.ReplaceAll(".txt", ".root"); 

	std::ifstream filelist(filename); 
	std::string file; 
	while(std::getline(filelist, file)) 
	{
		if (!file.empty()) chain->Add(file.c_str()); 
	}

	//chain->Print(); 


	auto dataframe = RDataFrame(*chain); 


	std::cout << "a total of " << chain->GetEntries() << " events" << std::endl; 

	
	//dataframe.Display(); 

	

	// Defining the delta
	auto P = [](double pt, double eta, double phi, double m) {
		TLorentzVector V; 
		V.SetPtEtaPhiM(pt, eta, phi, m); 
		return V; 
	}; 

	auto P_v = [](std::vector<float>& pt, std::vector<float>& eta, std::vector<float>& phi, std::vector<float>& m) {
		size_t vecSize = pt.size(); 
		assert(eta.size() == vecSize and phi.size() == vecSize and m.size() == vecSize); 
		std::vector<TLorentzVector> result; 
		for (unsigned int i=0; i<vecSize; i++) 
		{
			TLorentzVector V; 
			V.SetPtEtaPhiM(pt.at(i), eta.at(i), phi.at(i), m.at(i)); 
			result.push_back(V); 
		}
		return result; 
	}; 

	auto invMass = [](TLorentzVector V1, TLorentzVector V2) {
		auto V = V1 + V2; 
		return V.M(); 
	}; 

	auto invMass_v = [](std::vector<TLorentzVector>& V1, std::vector<TLorentzVector>& V2) {
		assert(V1.size() == V2.size()); 
		std::vector<float> result; 
		std::cout << "Size of branch (vector): " << V1.size() << std::endl; 
		for (unsigned int i=0; i<V1.size(); i++) 
		{
			auto V = V1.at(i) + V2.at(i); 
			result.push_back(V.M()); 
		}
		return result; 
	}; 

	//auto invMass_v2 = [invMass](std::vector<TLorentzVector>& V1, std::vector<TLorentzVector>& V2) {
	//	assert(V1.size() == V2.size()); 
	//	std::vector<float> result; 
	//	for (unsigned int i=0; i<V1.size(); i++) 
	//	{
	//		result.push_back(std::invoke(invMass, V1, V2)); 
	//	}
	//	return result; 
	//}; 

	auto mass = [](TLorentzVector& V) {
		return V.M(); 
	}; 

	
	

	

	std::atomic<int> count; 
  auto initCounter = [&count] { count.store(0); };

	std::call_once(flag, initCounter); 


	auto AddTarget = [&count](const ROOT::RVec<float>& px, const ROOT::RVec<int>& k1idx, const ROOT::RVec<int>& k2idx, const ROOT::RVec<int>& k3idx, const ROOT::RVec<int>& k4idx) 
	{

				int N = px.size(); 

				//std::cout << "Size of k1: " << k1idx.size() << " and k2 " << k2idx.size() << std::endl; 
				//assert(k1idx.size() <= 1); 
				//assert(k2idx.size() <= 1); 
				//assert(k3idx.size() <= 1); 
				//assert(k4idx.size() <= 1); 
				

				const int k1 = k1idx.at(0); 
				const int k2 = k2idx.at(0); 
				const int k3 = k3idx.at(0); 
				const int k4 = k4idx.at(0); 

				ROOT::RVec<int> truthMask(N, 0); 

				for (auto k1 : k1idx) 
				{
					truthMask[k1] = 1; 
				}
				for (auto k2 : k2idx) 
				{
					truthMask[k2] = 1; 
				}
				for (auto k3 : k3idx) 
				{
					truthMask[k3] = 1; 
				}
				for (auto k4 : k4idx) 
				{
					truthMask[k4] = 1; 
				}



				if (count % 1000 == 0) std::cout << "processed " << count << " events... " << std::endl;

				count++; 

				return truthMask; 
	};
	// Could use the following type: std::function<Tau (std::vector<Tau>, const int)>


	auto AddMask = [&count](const ROOT::RVec<float>& px) 
	{

				int N = px.size(); 


				ROOT::RVec<int> truthMask(N, 0); 



				int c = count++;
				if (c % 1000 == 0) std::cout << "processed " << c << " events... " << std::endl;
				

				return truthMask; 
	};



	auto augmented = dataframe.Define("dummy", []() {return 1;}, {});
	if (isData) 
	{
		augmented = dataframe.Define("ProbeTracks_isSig", AddMask, {"ProbeTracks_pt"});
	}
	else
	{
		augmented = dataframe.Define("ProbeTracks_isSig", AddTarget, {"ProbeTracks_pt", "BsToPhiPhiTo4K_k1_idx", "BsToPhiPhiTo4K_k2_idx", "BsToPhiPhiTo4K_k3_idx", "BsToPhiPhiTo4K_k4_idx"});
	}

	
	
	
	/*#include "stringbranches.gcf"

	for (auto branch : stringbranches) // Hack to fix string branche 
	{
		pimped = pimped.Redefine(branch, [](const ROOT::RVec<std::string> &v) {return std::vector<std::string>(v.begin(), v.end());}, {branch}); 
	}

	const std::vector<std::string> blacklist = {"v_Bcandidates", "b_tau"}; */

	//pimped.Snapshot(filemanager.GetObject(outIndentifier), filemanager.GetFile(outIndentifier), purgeColumns(pimped.GetColumnNames(), blacklist)); 
	augmented.Snapshot(chain->GetName(), outname.Data()); 

	std::cout << "Processed " << count.load() << " events. " << std::endl;


}

