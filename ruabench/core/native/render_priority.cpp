// Request explicit Vulkan queue priority only in the independent renderer.
#define VK_NO_PROTOTYPES
#include "vulkan/vk_layer.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

struct InstanceDispatch { PFN_vkGetInstanceProcAddr next; PFN_vkDestroyInstance destroy; PFN_vkEnumeratePhysicalDevices enumerate; PFN_vkEnumeratePhysicalDeviceGroups groups; PFN_vkCreateDevice create; PFN_vkEnumerateDeviceExtensionProperties extensions; };
struct DeviceDispatch { PFN_vkGetDeviceProcAddr next; PFN_vkDestroyDevice destroy; };
static std::mutex guard;
static std::unordered_map<VkInstance,InstanceDispatch> instances;
static std::unordered_map<VkPhysicalDevice,VkInstance> physicals;
static std::unordered_map<VkDevice,DeviceDispatch> devices;
extern "C" VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance,const char*);
extern "C" VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice,const char*);
static InstanceDispatch dispatch(VkInstance instance) {
 std::lock_guard<std::mutex> lock(guard);
 auto entry=instances.find(instance);return entry==instances.end()?InstanceDispatch{}:entry->second;
}
extern "C" VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo *info,const VkAllocationCallbacks *alloc,VkInstance *instance) {

 auto chain=(VkLayerInstanceCreateInfo*)info->pNext;
 while(chain && (chain->sType!=VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO || chain->function!=VK_LAYER_LINK_INFO))chain=(VkLayerInstanceCreateInfo*)chain->pNext;
 if(!chain)return VK_ERROR_INITIALIZATION_FAILED;
 auto next=chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
 auto create=(PFN_vkCreateInstance)next(VK_NULL_HANDLE,"vkCreateInstance");
 chain->u.pLayerInfo=chain->u.pLayerInfo->pNext;

 VkResult result=create(info,alloc,instance);

 if(result==VK_SUCCESS){std::lock_guard<std::mutex> lock(guard);instances[*instance]={next,(PFN_vkDestroyInstance)next(*instance,"vkDestroyInstance"),(PFN_vkEnumeratePhysicalDevices)next(*instance,"vkEnumeratePhysicalDevices"),(PFN_vkEnumeratePhysicalDeviceGroups)next(*instance,"vkEnumeratePhysicalDeviceGroups"),(PFN_vkCreateDevice)next(*instance,"vkCreateDevice"),(PFN_vkEnumerateDeviceExtensionProperties)next(*instance,"vkEnumerateDeviceExtensionProperties")};}
 return result;
}
extern "C" VK_LAYER_EXPORT void VKAPI_CALL vkDestroyInstance(VkInstance instance,const VkAllocationCallbacks *alloc) {
 auto d=dispatch(instance);
 if(!d.destroy)return;
 d.destroy(instance,alloc);
 std::lock_guard<std::mutex> lock(guard);
 instances.erase(instance);
 for(auto i=physicals.begin();i!=physicals.end();) {if(i->second==instance)i=physicals.erase(i);else ++i;}
}
extern "C" VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance instance,uint32_t *count,VkPhysicalDevice *values) {
 auto d=dispatch(instance);
 if(!d.enumerate)return VK_ERROR_INITIALIZATION_FAILED;
 auto result=d.enumerate(instance,count,values);
 if(values && (result==VK_SUCCESS || result==VK_INCOMPLETE)) {
  std::lock_guard<std::mutex> lock(guard);for(uint32_t i=0;i<*count;i++)physicals[values[i]]=instance;
 }
 return result;
}
extern "C" VK_LAYER_EXPORT VkResult VKAPI_CALL vkEnumeratePhysicalDeviceGroups(VkInstance instance,uint32_t *count,VkPhysicalDeviceGroupProperties *values) {
 auto d=dispatch(instance);
 if(!d.groups)return VK_ERROR_INITIALIZATION_FAILED;
 auto result=d.groups(instance,count,values);
 if(values && (result==VK_SUCCESS || result==VK_INCOMPLETE)) {
  std::lock_guard<std::mutex> lock(guard);
  for(uint32_t i=0;i<*count;i++)for(uint32_t j=0;j<values[i].physicalDeviceCount;j++)physicals[values[i].physicalDevices[j]]=instance;
 }
 return result;
}
extern "C" VK_LAYER_EXPORT VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice physical,const VkDeviceCreateInfo *info,const VkAllocationCallbacks *alloc,VkDevice *device) {
 auto chain=(VkLayerDeviceCreateInfo*)info->pNext;
 while(chain && (chain->sType!=VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO || chain->function!=VK_LAYER_LINK_INFO))chain=(VkLayerDeviceCreateInfo*)chain->pNext;
 if(!chain)return VK_ERROR_INITIALIZATION_FAILED;
 VkInstance instance;
 {std::lock_guard<std::mutex> lock(guard);auto it=physicals.find(physical);if(it==physicals.end())return VK_ERROR_INITIALIZATION_FAILED;instance=it->second;}
 auto gdpa=chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
 auto create=dispatch(instance).create;
 if(!create)return VK_ERROR_INITIALIZATION_FAILED;
 chain->u.pLayerInfo=chain->u.pLayerInfo->pNext;
 std::vector<VkDeviceQueueCreateInfo> queues(info->pQueueCreateInfos,info->pQueueCreateInfos+info->queueCreateInfoCount);
 std::vector<VkDeviceQueueGlobalPriorityCreateInfoKHR> priorities(queues.size());
 for(size_t i=0;i<queues.size();i++) {
  auto head=(const VkBaseInStructure*)queues[i].pNext;
  for(auto node=head;node;node=node->pNext) {
   if(node->sType==VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR && node!=head) {
    std::fprintf(stderr,"RUABENCH_PRIORITY unsupported nested priority structure\n");return VK_ERROR_INITIALIZATION_FAILED;
   }
  }
  auto &value=priorities[i];value.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
  value.pNext=head && head->sType==value.sType ? head->pNext : head;
  value.globalPriority=VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
  queues[i].pNext=&value;
 }
 std::vector<const char*> extensions(info->ppEnabledExtensionNames,info->ppEnabledExtensionNames+info->enabledExtensionCount);
 bool exists=false;
 for(auto name:extensions)if(!std::strcmp(name,"VK_KHR_global_priority")||!std::strcmp(name,"VK_EXT_global_priority"))exists=true;
 if(!exists) {
  auto enumerate=dispatch(instance).extensions;
  uint32_t count=0;
  if(!enumerate || enumerate(physical,nullptr,&count,nullptr)!=VK_SUCCESS)return VK_ERROR_EXTENSION_NOT_PRESENT;
  std::vector<VkExtensionProperties> available(count);
  auto enumerated=enumerate(physical,nullptr,&count,available.data());
  if(enumerated!=VK_SUCCESS)return enumerated;
  const char *selected=nullptr;
  for(const auto &extension:available) {
   if(!std::strcmp(extension.extensionName,"VK_KHR_global_priority")) {selected="VK_KHR_global_priority";break;}
   if(!std::strcmp(extension.extensionName,"VK_EXT_global_priority")) selected="VK_EXT_global_priority";
  }
  if(!selected) {
   std::fprintf(stderr,"RUABENCH_PRIORITY device lacks global queue priority support\n");
   return VK_ERROR_EXTENSION_NOT_PRESENT;
  }
  extensions.push_back(selected);
 }
 auto changed=*info;changed.pQueueCreateInfos=queues.data();changed.ppEnabledExtensionNames=extensions.data();changed.enabledExtensionCount=(uint32_t)extensions.size();
 auto result=create(physical,&changed,alloc,device);
 std::fprintf(stderr,"RUABENCH_PRIORITY requested %s queues=%u create_result=%d\n","HIGH",changed.queueCreateInfoCount,result);
 if(const char *path=std::getenv("RUABENCH_RENDER_PRIORITY_STATUS")) {
  std::ofstream status(path);
  status << "{\"priority\":\"" << "high" << "\",\"queues\":" << changed.queueCreateInfoCount
         << ",\"result\":" << result << "}\n";
 }
 if(result==VK_SUCCESS){std::lock_guard<std::mutex> lock(guard);devices[*device]={gdpa,(PFN_vkDestroyDevice)gdpa(*device,"vkDestroyDevice")};}
 return result;
}
extern "C" VK_LAYER_EXPORT void VKAPI_CALL vkDestroyDevice(VkDevice device,const VkAllocationCallbacks *alloc) {
 DeviceDispatch d;
 {std::lock_guard<std::mutex> lock(guard);auto entry=devices.find(device);if(entry==devices.end())return;d=entry->second;devices.erase(entry);}
 d.destroy(device,alloc);
}
extern "C" VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,const char *name) {
 if(!std::strcmp(name,"vkGetDeviceProcAddr"))return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
 if(!std::strcmp(name,"vkDestroyDevice"))return (PFN_vkVoidFunction)vkDestroyDevice;
 PFN_vkGetDeviceProcAddr next;
 {std::lock_guard<std::mutex> lock(guard);auto it=devices.find(device);if(it==devices.end())return nullptr;next=it->second.next;}
 return next(device,name);
}
extern "C" VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,const char *name) {

 #define ENTRY(x) if(!std::strcmp(name,#x))return (PFN_vkVoidFunction)x
 ENTRY(vkGetInstanceProcAddr);ENTRY(vkGetDeviceProcAddr);ENTRY(vkCreateInstance);ENTRY(vkDestroyInstance);
 ENTRY(vkEnumeratePhysicalDevices);ENTRY(vkEnumeratePhysicalDeviceGroups);ENTRY(vkCreateDevice);ENTRY(vkDestroyDevice);
 if(!std::strcmp(name,"vkEnumeratePhysicalDeviceGroupsKHR"))return (PFN_vkVoidFunction)vkEnumeratePhysicalDeviceGroups;
 #undef ENTRY
 if(instance==VK_NULL_HANDLE)return nullptr;
 auto d=dispatch(instance);return d.next?d.next(instance,name):nullptr;
}
extern "C" VK_LAYER_EXPORT VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *version) {
 if(!version || version->loaderLayerInterfaceVersion<2)return VK_ERROR_INITIALIZATION_FAILED;
 if(version->loaderLayerInterfaceVersion>2)version->loaderLayerInterfaceVersion=2;
 version->pfnGetInstanceProcAddr=vkGetInstanceProcAddr;
 version->pfnGetDeviceProcAddr=vkGetDeviceProcAddr;
 version->pfnGetPhysicalDeviceProcAddr=(PFN_GetPhysicalDeviceProcAddr)vkGetInstanceProcAddr;
 return VK_SUCCESS;
}
