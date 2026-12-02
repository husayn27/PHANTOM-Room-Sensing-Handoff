#import <Foundation/Foundation.h>
#import <CoreBluetooth/CoreBluetooth.h>
#include <stdio.h>

@interface PhoneCheck : NSObject<CBCentralManagerDelegate>
@property(nonatomic,strong) CBCentralManager *radio;
@property(nonatomic) BOOL sawDefault;
@property(nonatomic) BOOL sawOther;
@end
@implementation PhoneCheck
- (void)centralManagerDidUpdateState:(CBCentralManager *)manager {
    switch (manager.state) {
        case CBManagerStatePoweredOn: {
            puts("Checking nearby advertisements for 15 seconds. Keep LightBlue open.");
            [manager scanForPeripheralsWithServices:nil options:nil];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15*NSEC_PER_SEC), dispatch_get_main_queue(), ^{
                [manager stopScan];
                if (self.sawDefault) puts("Saw the default 1111 service. Check the Service UUID inside Blank, then restart advertising.");
                else if (self.sawOther) puts("The Mac received BLE traffic but did not see the PHANTOM service. Check Blank's service and advertising switch.");
                else puts("The Mac received no BLE advertisements during the check. Phone configuration is still unverified.");
                exit(1);
            });
            break; }
        case CBManagerStateUnauthorized: puts("Allow Bluetooth for this check in Mac System Settings > Privacy & Security > Bluetooth."); exit(2);
        case CBManagerStatePoweredOff: puts("Turn on Bluetooth on the Mac and rerun."); exit(2);
        case CBManagerStateUnsupported: puts("Bluetooth scanning is unavailable on this Mac."); exit(2);
        default: break;
    }
}
- (void)centralManager:(CBCentralManager *)manager didDiscoverPeripheral:(CBPeripheral *)peripheral advertisementData:(NSDictionary *)advert RSSI:(NSNumber *)rssi {
    self.sawOther = YES;
    NSArray *services = advert[CBAdvertisementDataServiceUUIDsKey];
    if ([services containsObject:[CBUUID UUIDWithString:@"8e301701-b315-42bd-8017-8c2b54f47aa1"]]) {
        printf("Mac received the PHANTOM service at %ld dBm. If the boards still show no phone, investigate the receiver firmware.\n",(long)rssi.integerValue);
        [manager stopScan]; exit(0);
    }
    if ([services containsObject:[CBUUID UUIDWithString:@"1111"]]) self.sawDefault = YES;
}
@end
@interface TestBeacon : NSObject<CBPeripheralManagerDelegate>
@property(nonatomic,strong) CBPeripheralManager *radio;
@end
@implementation TestBeacon
- (void)peripheralManagerDidUpdateState:(CBPeripheralManager *)manager {
    if (manager.state == CBManagerStatePoweredOn) {
        CBUUID *service = [CBUUID UUIDWithString:@"8e301701-b315-42bd-8017-8c2b54f47aa1"];
        [manager startAdvertising:@{CBAdvertisementDataServiceUUIDsKey: @[service]}];
    } else if (manager.state != CBManagerStateUnknown && manager.state != CBManagerStateResetting) {
        puts("Mac Bluetooth advertising unavailable. Check Bluetooth is on and Terminal has Bluetooth permission."); exit(2);
    }
}
- (void)peripheralManagerDidStartAdvertising:(CBPeripheralManager *)manager error:(NSError *)error {
    if (error) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); exit(2); }
    puts("Mac test beacon running for 20 seconds. Watch the three board readings.");
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 20*NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        [manager stopAdvertising]; puts("Mac test beacon stopped."); exit(0);
    });
}
@end
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc == 2 && strcmp(argv[1], "--beacon") == 0) {
            __attribute__((objc_precise_lifetime)) TestBeacon *beacon = [TestBeacon new];
            beacon.radio = [[CBPeripheralManager alloc] initWithDelegate:beacon queue:nil];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 60*NSEC_PER_SEC), dispatch_get_main_queue(), ^{
                puts("Mac Bluetooth advertising timed out."); exit(2);
            });
            [[NSRunLoop mainRunLoop] run];
            return 0;
        }
        PhoneCheck *check = [PhoneCheck new];
        check.radio = [[CBCentralManager alloc] initWithDelegate:check queue:nil];
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 45*NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            puts("Bluetooth did not finish the check. Check Mac Bluetooth permission and retry."); exit(2);
        });
        [[NSRunLoop mainRunLoop] run];
        (void)check.radio;
    }
}
