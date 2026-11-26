# Build with the GNU compiler only; no external libraries.
CXX = g++
CXXFLAGS = -O2 -Wall

ekhi: ekhi_core.o ekhi_objectives.o
	$(CXX) $(CXXFLAGS) -o ekhi ekhi_core.o ekhi_objectives.o

ekhi_core.o: ekhi_core.cc ekhi.h
	$(CXX) $(CXXFLAGS) -c ekhi_core.cc

ekhi_objectives.o: ekhi_objectives.cc ekhi.h
	$(CXX) $(CXXFLAGS) -c ekhi_objectives.cc

clean:
	rm -f *.o ekhi
