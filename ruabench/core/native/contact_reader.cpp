// Batch contact reduction through the public Omni PhysX interface.
#include <carb/BindingsUtils.h>
#include <omni/physx/IPhysxSimulation.h>
#ifdef RUABENCH_PHYSX_SOLVER_API
#include <pxr/usd/sdf/path.h>
#include <omni/physx/IPhysx.h>
#include <PxScene.h>
#endif
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

CARB_BINDINGS("ruabench.contact_reader", "python");
namespace py = pybind11;
namespace op = omni::physx;

template<typename Visitor>
static void scanContacts(const op::ContactEventHeader* headers, uint32_t headerCount,
                         const op::ContactData* data, uint32_t dataCount, Visitor visit)
{
    if ((headerCount && !headers) || (dataCount && !data))
        throw std::runtime_error("PhysX returned a null contact buffer");
    for (uint32_t i = 0; i < headerCount; ++i)
    {
        const auto& header = headers[i];
        // LOST events can refer to destroyed shapes and unusable point ranges.
        if (!header.numContactData || header.type == op::ContactEventType::eCONTACT_LOST)
            continue;
        if (header.contactDataOffset > dataCount ||
            header.numContactData > dataCount - header.contactDataOffset)
            throw std::runtime_error("contact range outside PhysX buffer");
        double minimum = data[header.contactDataOffset].separation;
        double touchingMinimum = minimum;
        for (uint32_t j = 1; j < header.numContactData; ++j)
        {
            const double separation = data[header.contactDataOffset + j].separation;
            if (separation < minimum)
                minimum = separation;
            // A leading NaN is retained in history, but later points can touch.
            if (std::isnan(touchingMinimum) || separation < touchingMinimum)
                touchingMinimum = separation;
        }
        visit(header, minimum, touchingMinimum);
    }
}

class InterfaceOwner
{
public:
    InterfaceOwner() : simulation(carb::getFramework()->tryAcquireInterface<op::IPhysxSimulation>())
    {
        if (!simulation)
            throw std::runtime_error("contact reader headers do not match the active PhysX interface");
    }
    ~InterfaceOwner() { carb::getFramework()->releaseInterface(simulation); }
    op::IPhysxSimulation* simulation;
};

class Reader
{
public:
    Reader()
    {
        // Carbonite tracks interface ownership per client, not per Python reader.
        // A weak reference never keeps the SDK alive after the last reader closes.
        static std::weak_ptr<InterfaceOwner> shared;
        owner = shared.lock();
        if (!owner)
        {
            owner = std::make_shared<InterfaceOwner>();
            shared = owner;
        }
    }
    ~Reader() { close(); }

    void subscribe()
    {
        if (!owner || subscription != op::kInvalidSubscriptionId)
            throw std::runtime_error("contact reader cannot subscribe twice or after closing");
        subscription = owner->simulation->subscribePhysicsContactReportEvents(onContact, this);
        if (subscription == op::kInvalidSubscriptionId)
            throw std::runtime_error("PhysX contact subscription failed");
    }

    void accumulate(const py::function& describe, double time)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (callbackError)
                std::rethrow_exception(callbackError);
            pending.swap(drained);
        }
        for (const Row& row : drained)
        {
            auto entry = details.find(row.key);
            if (entry == details.end())
                entry = details.emplace(row.key, describePair(describe, row.key)).first;
            auto& detail = entry->second;
            if (!(row.touchingMinimum <= detail.threshold))
                continue;

            auto& pair = *detail.pair;
            if (pair.seen != generation)
            {
                pair.seen = generation;
                current.push_back(&pair);
            }
            if (!pair.history.steps)
                pair.minimum = row.minimum;
            else if (row.minimum < pair.minimum)
                pair.minimum = row.minimum;
            pair.history.touch(time);

            for (auto* robot : detail.robots)
            {
                if (!robot->history.steps)
                    seenRobots.push_back(robot);
                robot->history.touch(time);
                robot->lastPair = &pair;
            }
        }
        drained.clear();
    }

    void beginStep()
    {
        current.clear();
        ++generation;
    }

    void setRecording(bool enabled)
    {
        std::lock_guard<std::mutex> lock(mutex);
        recording = enabled;
    }

    py::list currentPairs()
    {
        const bool same = current.size() == sorted.size()
            && std::all_of(sorted.begin(), sorted.end(), [this](auto* pair) {
                return pair->seen == generation;
            });
        if (!same)
        {
            sorted = current;
            std::sort(sorted.begin(), sorted.end(), [](auto* a, auto* b) { return *a->key < *b->key; });
            cachedPairs = py::list();
            for (auto* pair : sorted)
                cachedPairs.append(pair->names);
        }
        return py::reinterpret_steal<py::list>(
            PyList_GetSlice(cachedPairs.ptr(), 0, PyList_GET_SIZE(cachedPairs.ptr())));
    }

    py::list pairHistory() const
    {
        py::list rows;
        for (const auto& entry : pairs)
        {
            const auto& pair = entry.second;
            if (!pair.history.steps)
                continue;
            auto row = pair.history.snapshot();
            row["pair"] = py::list(pair.names);
            row["min_separation_m"] = pair.minimum;
            rows.append(row);
        }
        return rows;
    }

    py::dict robotHistory() const
    {
        py::dict rows;
        for (const auto* robot : seenRobots)
        {
            auto row = robot->history.snapshot();
            row["last_pair"] = py::list(robot->lastPair->names);
            rows[py::str(*robot->key)] = row;
        }
        return rows;
    }

    void resetHistory()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending.clear();
            drained.clear();
        }
        beginStep();
        sorted.clear();
        cachedPairs = py::list();
        seenRobots.clear();
        for (auto& entry : pairs)
            entry.second.history = {};
        for (auto& entry : robots)
            entry.second.history = {};
    }

    void close()
    {
        if (subscription != op::kInvalidSubscriptionId)
        {
            owner->simulation->unsubscribePhysicsContactReportEvents(subscription);
            subscription = op::kInvalidSubscriptionId;
        }
        resetHistory();
        details.clear();
        pairs.clear();
        robots.clear();
        owner.reset();
    }

private:
    using Collider = decltype(op::ContactEventHeader::collider0);
    using Key = std::pair<Collider, Collider>;
    struct KeyHash
    {
        size_t operator()(const Key& key) const
        {
            return std::hash<Collider>{}(key.first) ^ (std::hash<Collider>{}(key.second) << 1);
        }
    };
    struct History
    {
        double first = 0, last = 0;
        uint64_t steps = 0;

        void touch(double time)
        {
            if (!steps)
                first = time;
            if (!steps || last != time)
                ++steps;
            last = time;
        }

        py::dict snapshot() const
        {
            py::dict row;
            row["first_time_s"] = first;
            row["last_time_s"] = last;
            row["physics_steps"] = steps;
            return row;
        }
    };
    using PairName = std::pair<std::string, std::string>;
    struct Pair
    {
        const PairName* key = nullptr;
        py::tuple names;
        History history;
        double minimum = 0;
        uint64_t seen = 0;
    };
    struct Robot
    {
        const std::string* key = nullptr;
        History history;
        const Pair* lastPair = nullptr;
    };
    struct Detail
    {
        double threshold;
        Pair* pair;
        std::vector<Robot*> robots;
    };

    Detail describePair(const py::function& describe, Key key)
    {
        const auto description = describe(py::make_tuple(key.first, key.second)).cast<py::tuple>();
        const auto names = description[0].cast<py::tuple>();
        auto found = pairs.try_emplace({names[0].cast<std::string>(), names[1].cast<std::string>()});
        if (found.second)
        {
            found.first->second.key = &found.first->first;
            found.first->second.names = names;
        }
        Detail result{description[1].cast<double>(), &found.first->second, {}};
        for (py::handle entity : description[2])
        {
            auto robot = robots.try_emplace(entity.cast<std::string>());
            if (robot.second)
                robot.first->second.key = &robot.first->first;
            result.robots.push_back(&robot.first->second);
        }
        return result;
    }

    struct Row
    {
        Key key;
        double minimum;
        double touchingMinimum;
    };
    static void onContact(const op::ContactEventHeader* headers, uint32_t headerCount,
                          const op::ContactData* data, uint32_t dataCount, void* user)
    {
        Reader& reader = *static_cast<Reader*>(user);
        std::lock_guard<std::mutex> lock(reader.mutex);
        if (!reader.recording)
            return;
        try
        {
            scanContacts(headers, headerCount, data, dataCount,
                         [&](const auto& header, double minimum, double touchingMinimum) {
                reader.pending.push_back({{header.collider0, header.collider1}, minimum, touchingMinimum});
            });
        }
        catch (...)
        {
            reader.callbackError = std::current_exception();
        }
    }

    std::shared_ptr<InterfaceOwner> owner;
    op::SubscriptionId subscription = op::kInvalidSubscriptionId;
    std::mutex mutex;
    bool recording = true;
    std::vector<Row> pending;
    std::vector<Row> drained;
    std::exception_ptr callbackError;
    std::unordered_map<Key, Detail, KeyHash> details;
    uint64_t generation = 1;
    std::map<PairName, Pair> pairs;
    std::map<std::string, Robot> robots;
    std::vector<Pair*> current;
    std::vector<Pair*> sorted;
    std::vector<Robot*> seenRobots;
    py::list cachedPairs;
};


#ifdef RUABENCH_PHYSX_SOLVER_API
static py::dict configureSolverBatch(const std::string& scenePath, uint32_t batchSize)
{
    if (!batchSize)
        throw std::invalid_argument("solver batch size must be positive");
    auto* framework = carb::getFramework();
    std::shared_ptr<op::IPhysx> api(
        framework->tryAcquireInterface<op::IPhysx>(),
        [framework](op::IPhysx* value) { if (value) framework->releaseInterface(value); });
    if (!api)
        throw std::runtime_error("matching public IPhysx interface is unavailable");
    auto* scene = static_cast<physx::PxScene*>(
        api->getPhysXPtr(pxr::SdfPath(scenePath), op::ePTScene));
    if (!scene)
        throw std::runtime_error("the requested PhysX scene is not initialized");
    if (scene->getFlags() & physx::PxSceneFlag::eENABLE_GPU_DYNAMICS)
        throw std::invalid_argument("solver batching currently supports CPU PhysX");
    const auto previous = scene->getSolverBatchSize();
    scene->setSolverBatchSize(batchSize);
    const auto actual = scene->getSolverBatchSize();
    if (actual != batchSize)
        throw std::runtime_error("PhysX did not apply the requested solver batch size");
    py::dict result;
    result["previous"] = previous;
    result["actual"] = actual;
    return result;
}
#endif

PYBIND11_MODULE(_contact_reader, module)
{
    module.attr("CONTACT_READER_API") = 3;
#ifdef RUABENCH_PHYSX_SOLVER_API
    module.def("configure_solver_batch", &configureSolverBatch);
#endif
    py::class_<Reader>(module, "Reader")
        .def(py::init<>())
        .def("subscribe", &Reader::subscribe)
        .def("accumulate", &Reader::accumulate)
        .def("begin_step", &Reader::beginStep)
        .def("set_recording", &Reader::setRecording)
        .def("current_pairs", &Reader::currentPairs)
        .def("pair_history", &Reader::pairHistory)
        .def("robot_history", &Reader::robotHistory)
        .def("reset_history", &Reader::resetHistory)
        .def("close", &Reader::close);
}
